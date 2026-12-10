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
"""
Test CuTe DSL fp4_paged_mqa_logits kernel against a pure PyTorch reference.

The main numerical path uses an fp32 epilogue and bf16 output across every
supported epilogue subtile count.
"""

from itertools import combinations, product

import pytest
import torch

from tensorrt_llm import deep_gemm
from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import DSAVanillaIndexer
from tensorrt_llm._utils import get_sm_version

# Support both pytest package imports and the standalone benchmark entry point.
if __package__:
    from ._indexer_reference import paged_mqa_logits
else:
    from _indexer_reference import paged_mqa_logits

skip_not_sm100 = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason=f"CuTe DSL FP4 Paged MQA Logits only supports SM 100/103, got SM {get_sm_version()}",
)


# ---------------------------------------------------------------------------
# T1: FP4 quant helpers (inlined verbatim from DeepGEMM/deep_gemm/utils/math.py).
# Keep this file self-contained — do not import from upstream DeepGEMM.
# ---------------------------------------------------------------------------


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_div_tensor(x: torch.Tensor, y: int) -> torch.Tensor:
    return (x + y - 1) // y


# ---------------------------------------------------------------------------
# T4: KV-cache packing helper (1:1 from DeepGEMM/tests/test_attention.py).
# ---------------------------------------------------------------------------


def _apply_utccp_chunk_layout(sf_per_block: torch.Tensor) -> torch.Tensor:
    """Reorder SF tokens within each 128-token atom to UTCCP chunk layout.

    Equivalent to the SMEM-side ``utccp_required_smem_warp_transpose``: maps
    linear token order [t0, t1, ..., t127] to chunk order
    [t0, t32, t64, t96, t1, t33, ...] per 128-int32 atom.

    Math: ``sf_out[m*4 + k] = sf_in[k*32 + m]`` per atom.

    Used when ``remove_online_sf_transpose=True`` so the kernel can skip the
    runtime warp_transpose. Only valid when phys_block_kv == 128 (1 phys
    block = 1 UTCCP atom of 128 tokens).
    """
    assert sf_per_block.size(-1) == 128, (
        f"chunk layout requires atom_size=128 (phys_block_kv=128); got {sf_per_block.size(-1)}"
    )
    new_shape = sf_per_block.shape[:-1] + (128,)
    return (
        sf_per_block.reshape(*sf_per_block.shape[:-1], 4, 32)
        .transpose(-1, -2)
        .contiguous()
        .reshape(*new_shape)
    )


def kv_cache_cast_to_fp4(x: torch.Tensor, remove_online_sf_transpose: bool = False):
    # page_size here = phys_block_kv (tokens per physical KV page).
    num_blocks, page_size, num_heads, head_dim = x.shape
    assert num_heads == 1 and head_dim == 128
    # Mirror the kernel's graceful fallback: chunk layout only valid for
    # page_size == 128 (1 phys page = 1 UTCCP atom of 128 tokens).
    if remove_online_sf_transpose and page_size != 128:
        print(
            f"[kv_cache_cast_to_fp4] remove_online_sf_transpose=True ignored: "
            f"requires page_size (phys_block_kv) == 128, got {page_size}. "
            f"Falling back to False."
        )
        remove_online_sf_transpose = False

    x_scaled, sf = DSAVanillaIndexer.quantize_fp4(
        x.view(-1, head_dim),
        use_ue8m0=True,
        gran_k=32,
        use_packed_ue8m0=True,
    )
    x_cast_back = DSAVanillaIndexer.dequantize_fp4(
        x_scaled,
        sf,
        gran_k=32,
        use_packed_ue8m0=True,
    ).view(num_blocks, page_size, 1, head_dim)
    x_fp4 = torch.empty(
        (num_blocks, page_size * (head_dim // 2 + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp4[:, : page_size * head_dim // 2] = x_scaled.view(
        num_blocks, page_size * head_dim // 2
    ).view(torch.uint8)

    # Reorder SF tokens to UTCCP chunk layout (mirrors what the in-kernel
    # warp_transpose would do at runtime), so the kernel can skip the
    # runtime SMEM transpose when remove_online_sf_transpose=True.
    sf_per_block = sf.view(num_blocks, page_size)  # (num_blocks, 128) int32
    if remove_online_sf_transpose:
        sf_per_block = _apply_utccp_chunk_layout(sf_per_block)
    x_fp4[:, page_size * head_dim // 2 :] = sf_per_block.view(torch.uint8)
    return (
        x_fp4.view(num_blocks, page_size, num_heads, head_dim // 2 + 4),
        x_cast_back.to(x.dtype),
    )


# ---------------------------------------------------------------------------
# Reference computation + numerics helpers.
# ---------------------------------------------------------------------------


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    """Cosine-style similarity used by DeepGEMM tests."""
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


# Tolerance table keyed by (epi_dtype, output_dtype) -> (atol, rtol).
ELEM_TOL = {
    (torch.float32, torch.float32): (5e-5, 1e-5),
    (torch.bfloat16, torch.bfloat16): (1e-2, 1e-2),
    (torch.float16, torch.float16): (1e-3, 1e-3),
    (torch.float32, torch.bfloat16): (1e-2, 1e-2),
    (torch.float32, torch.float16): (1e-3, 1e-3),
}


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------


def _case_axis(case: tuple[object, ...], indices: tuple[int, ...]) -> object:
    if len(indices) == 1:
        return case[indices[0]]
    return tuple(case[index] for index in indices)


def _assert_case_coverage(
    name: str,
    cases: tuple[tuple[object, ...], ...],
    expected_static_cases: tuple[tuple[object, ...], ...],
    dimensions: tuple[tuple[str, tuple[int, ...], tuple[object, ...]], ...],
) -> None:
    """Validate exact static keys and every pair among the listed dimensions."""
    static_width = len(expected_static_cases[0])
    actual_static_cases = tuple(case[:static_width] for case in cases)
    if len(actual_static_cases) != len(expected_static_cases) or set(actual_static_cases) != set(
        expected_static_cases
    ):
        raise AssertionError(f"{name}: static keys must each occur exactly once")

    for left, right in combinations(dimensions, 2):
        left_name, left_indices, left_values = left
        right_name, right_indices, right_values = right
        expected = set(product(left_values, right_values))
        actual = {
            (_case_axis(case, left_indices), _case_axis(case, right_indices)) for case in cases
        }
        if actual != expected:
            missing = expected - actual
            extra = actual - expected
            raise AssertionError(
                f"{name}: {left_name} x {right_name} coverage mismatch; "
                f"missing={missing}, extra={extra}"
            )


# Each tuple below enumerates compile-time dimensions. Runtime-only dimensions
# are assigned by deterministic mixed-level permutations.
_MAIN_NEXT_NS = (1, 2, 3)
_MAIN_PHYS_BLOCK_KVS = (32, 64, 128)
_MAIN_NUM_EPI_SUBTILES = (1, 2, 4)
_MAIN_BATCH_SIZES = (1, 4, 16)
_MAIN_AVG_CONTEXTS = (256, 4096, 8192, 16384, 32768)
_MAIN_FIX_LENGTHS = (False, True)
_MAIN_STATIC_CASES = tuple(product(_MAIN_NEXT_NS, _MAIN_PHYS_BLOCK_KVS, _MAIN_NUM_EPI_SUBTILES))
_MAIN_CORE_CASES = tuple(
    (
        next_n,
        phys_block_kv,
        num_epi_subtiles,
        _MAIN_BATCH_SIZES[(next_index + block_index + subtile_index) % len(_MAIN_BATCH_SIZES)],
        _MAIN_AVG_CONTEXTS[
            (next_index + 2 * block_index + 3 * subtile_index) % len(_MAIN_AVG_CONTEXTS)
        ],
        _MAIN_FIX_LENGTHS[(next_index + block_index + subtile_index) % len(_MAIN_FIX_LENGTHS)],
    )
    for next_index, next_n in enumerate(_MAIN_NEXT_NS)
    for block_index, phys_block_kv in enumerate(_MAIN_PHYS_BLOCK_KVS)
    for subtile_index, num_epi_subtiles in enumerate(_MAIN_NUM_EPI_SUBTILES)
)
_MAIN_CASES = _MAIN_CORE_CASES + (
    pytest.param(
        3,
        128,
        4,
        16,
        32768,
        True,
        id="max-pressure-n3-pbk128-sub4-b16-ctx32768-fixed",
    ),
)

_KERNEL_SPLIT_SHAPES = (
    (4, 2, 2, 64),  # even split
    (5, 2, 3, 64),  # uneven: 3 + 2
    (7, 3, 3, 64),  # uneven: 3 + 2 + 2, the indexer's pick for next_n=7
    (7, 2, 4, 32),  # 32 heads allow a 4-wide tile
)
_KERNEL_SPLIT_STATIC_CASES = tuple(
    split_shape + (phys_block_kv,)
    for split_shape in _KERNEL_SPLIT_SHAPES
    for phys_block_kv in (64, 128)
)
_KERNEL_SPLIT_CASES = tuple(
    split_shape
    + (
        phys_block_kv,
        (1, 8)[(split_index + block_index) % 2],
    )
    for split_index, split_shape in enumerate(_KERNEL_SPLIT_SHAPES)
    for block_index, phys_block_kv in enumerate((64, 128))
)

_EMISSION_NEXT_NS = (1, 2, 3)
_EMISSION_PHYS_BLOCK_KVS = (64, 128)
_EMISSION_BATCH_SIZES = (1, 4)
_EMISSION_AVG_CONTEXTS = (4096, 4224)
_EMISSION_FIX_LENGTHS = (False, True)


def _make_emission_cases(feature_values: tuple[object, ...]) -> tuple[tuple[object, ...], ...]:
    """Mix binary runtime dimensions across every emission static key."""
    return tuple(
        (
            next_n,
            phys_block_kv,
            feature,
            _EMISSION_BATCH_SIZES[(next_index + block_index + feature_index) % 2],
            _EMISSION_AVG_CONTEXTS[(next_index + block_index) % 2],
            _EMISSION_FIX_LENGTHS[(next_index + feature_index) % 2],
        )
        for next_index, next_n in enumerate(_EMISSION_NEXT_NS)
        for block_index, phys_block_kv in enumerate(_EMISSION_PHYS_BLOCK_KVS)
        for feature_index, feature in enumerate(feature_values)
    )


_BLOCK_META_STATIC_CASES = tuple(product((1, 2, 3), (64, 128), (True, False)))
_BLOCK_META_CASES = _make_emission_cases((True, False))
_SEED_COUNTS_STATIC_CASES = tuple(product((1, 2, 3), (64, 128), (False, True)))
_SEED_COUNTS_CASES = _make_emission_cases((False, True))

_CAND_STATIC_CASES = tuple(product((1, 3), (64, 128), ("roomy", "tight")))
_CAND_BUCKETED_STATIC_CASES = tuple(product((1, 2), (64, 128), ("roomy", "tight")))


def _make_candidate_cases(next_ns: tuple[int, ...]) -> tuple[tuple[object, ...], ...]:
    """Mix batch and context values across every candidate static key."""
    return tuple(
        (
            next_n,
            phys_block_kv,
            cap_mode,
            (1, 4)[(next_index + block_index + cap_index) % 2],
            (4096, 4224)[(next_index + block_index) % 2],
        )
        for next_index, next_n in enumerate(next_ns)
        for block_index, phys_block_kv in enumerate((64, 128))
        for cap_index, cap_mode in enumerate(("roomy", "tight"))
    )


_CAND_CASES = _make_candidate_cases((1, 3))
_CAND_BUCKETED_CASES = _make_candidate_cases((1, 2))

_assert_case_coverage(
    "main",
    _MAIN_CORE_CASES,
    _MAIN_STATIC_CASES,
    (
        ("next_n", (0,), _MAIN_NEXT_NS),
        ("phys_block_kv", (1,), _MAIN_PHYS_BLOCK_KVS),
        ("num_epi_subtiles", (2,), _MAIN_NUM_EPI_SUBTILES),
        ("batch_size", (3,), _MAIN_BATCH_SIZES),
        ("avg_ctx", (4,), _MAIN_AVG_CONTEXTS),
        ("fix_length", (5,), _MAIN_FIX_LENGTHS),
    ),
)
_assert_case_coverage(
    "kernel_split",
    _KERNEL_SPLIT_CASES,
    _KERNEL_SPLIT_STATIC_CASES,
    (
        ("split_shape", (0, 1, 2, 3), _KERNEL_SPLIT_SHAPES),
        ("phys_block_kv", (4,), (64, 128)),
        ("batch_size", (5,), (1, 8)),
    ),
)

_EMISSION_DIMENSIONS = (
    ("next_n", (0,), _EMISSION_NEXT_NS),
    ("phys_block_kv", (1,), _EMISSION_PHYS_BLOCK_KVS),
    ("feature", (2,), (False, True)),
    ("batch_size", (3,), _EMISSION_BATCH_SIZES),
    ("avg_ctx", (4,), _EMISSION_AVG_CONTEXTS),
    ("fix_length", (5,), _EMISSION_FIX_LENGTHS),
)
_assert_case_coverage(
    "block_meta",
    _BLOCK_META_CASES,
    _BLOCK_META_STATIC_CASES,
    _EMISSION_DIMENSIONS,
)
_assert_case_coverage(
    "seed_counts",
    _SEED_COUNTS_CASES,
    _SEED_COUNTS_STATIC_CASES,
    _EMISSION_DIMENSIONS,
)

_CANDIDATE_DIMENSIONS = (
    ("next_n", (0,), (1, 3)),
    ("phys_block_kv", (1,), (64, 128)),
    ("cap_mode", (2,), ("roomy", "tight")),
    ("batch_size", (3,), (1, 4)),
    ("avg_ctx", (4,), (4096, 4224)),
)
_assert_case_coverage(
    "cand",
    _CAND_CASES,
    _CAND_STATIC_CASES,
    _CANDIDATE_DIMENSIONS,
)
_assert_case_coverage(
    "cand_bucketed",
    _CAND_BUCKETED_CASES,
    _CAND_BUCKETED_STATIC_CASES,
    (
        ("next_n", (0,), (1, 2)),
        *_CANDIDATE_DIMENSIONS[1:],
    ),
)


@skip_not_sm100
@pytest.mark.parametrize(
    "next_n,phys_block_kv,num_epi_subtiles,batch_size,avg_ctx,fix_length",
    _MAIN_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits(
    next_n,
    phys_block_kv,
    num_epi_subtiles,
    batch_size,
    avg_ctx,
    fix_length,
):
    """Compare CuTe DSL FP4 kernel output against a pure PyTorch reference.

    Sweeps phys_block_kv ∈ {32, 64, 128} so the paged multi-block TMA path
    (phys_block_kv < compute tile = 128, NUM_BLOCKS_PER_MMA > 1) is covered
    in the same test as the single-block path.
    """
    num_heads = 64
    epi_dtype = torch.float32
    output_dtype = torch.bfloat16
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    head_dim = 128
    max_model_len = max(avg_ctx * 2, 2048)
    device = "cuda"

    # Context lengths.
    if fix_length:
        context_lens = torch.full(
            (batch_size,),
            avg_ctx,
            dtype=torch.int32,
            device=device,
        )
    else:
        lo = max(phys_block_kv, int(0.7 * avg_ctx))
        hi = int(1.3 * avg_ctx) + 1
        context_lens = torch.randint(
            lo,
            hi,
            (batch_size,),
            dtype=torch.int32,
            device=device,
        ).clamp(max=max_model_len)

    # Build block table over a randomized pool of physical blocks.
    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    total_blocks = num_blocks_per_seq.sum().item()
    num_total_blocks = total_blocks + batch_size * 2

    max_blocks_per_seq = num_blocks_per_seq.max().item()
    block_table = torch.zeros(
        (batch_size, max_blocks_per_seq),
        dtype=torch.int32,
        device=device,
    )
    block_idx_pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    offset = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = block_idx_pool[offset : offset + n_blks]
        offset += n_blks

    # Random Q / KV / weights.
    q = torch.randn(
        (batch_size, next_n, num_heads, head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim),
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.randn(
        (batch_size * next_n, num_heads),
        device=device,
        dtype=torch.float32,
    )

    # Quantize Q to packed FP4 + UE8M0 SF.
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim),
        use_ue8m0=True,
        gran_k=32,
        use_packed_ue8m0=True,
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    q_simulated = (
        DSAVanillaIndexer.dequantize_fp4(
            q_packed,
            sf_q_packed,
            gran_k=32,
            use_packed_ue8m0=True,
        )
        .view(batch_size, next_n, num_heads, head_dim)
        .to(torch.bfloat16)
    )

    # Quantize KV cache to fused FP4 layout.
    # Exercise the remove_online_sf_transpose path when supported (only valid
    # for phys_block_kv=128). For other page sizes, both host helper and
    # kernel silently fall back to False, but we skip enabling to avoid
    # fallback print noise during the test sweep.
    remove_online_sf_transpose = phys_block_kv == 128

    kv_fused, kv_simulated = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )

    # Schedule metadata. DG c491439e requires 2D context_lens, and block_kv
    # must be 64 to align metadata SPLIT_KV (= block_kv*4) with the compute
    # kernel's hardcoded 256 (see DSA_DG_C491439E_MIGRATION_NOTES.md).
    DG_METADATA_BLOCK_KV = 64
    num_sms = deep_gemm.get_num_sms()
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), DG_METADATA_BLOCK_KV, num_sms
    )

    # Reference fp32 computation on the dequantized inputs.
    # Cast inputs to fp32 so the ref matmul stays in fp32; otherwise the
    # bf16 path inside torch.matmul introduces ~1e-3 relative error per
    # multiply which compounds to ~0.3 max_abs for our 128-elem dot products,
    # masking the kernel's true precision.
    ref = paged_mqa_logits(
        q_simulated.float(),
        kv_simulated.float(),
        weights,
        context_lens,
        context_lens,
        block_table,
        max_model_len,
    )

    # Call the FP4 kernel.
    logits = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        num_epi_subtiles=num_epi_subtiles,
        epi_dtype=epi_dtype,
        output_dtype=output_dtype,
        remove_online_sf_transpose=remove_online_sf_transpose,
    )

    assert logits.dtype == output_dtype

    # Mask out-of-context positions before comparison.
    positions = (
        torch.arange(max_model_len, device=device).unsqueeze(0).expand(batch_size * next_n, -1)
    )
    offsets = torch.arange(batch_size * next_n, device=device)
    limits = (context_lens[offsets // next_n] - next_n + offsets % next_n).unsqueeze(1)
    neginf_mask = ~(positions <= limits)

    logits_masked = logits.float().masked_fill(neginf_mask, 0)
    ref_masked = ref.float().masked_fill(neginf_mask, 0)
    finite = torch.isfinite(logits_masked) & torch.isfinite(ref_masked)
    logits_clean = logits_masked.masked_fill(~finite, 0)
    ref_clean = ref_masked.masked_fill(~finite, 0)

    atol, rtol = ELEM_TOL[(epi_dtype, output_dtype)]

    valid = (~neginf_mask) & finite
    diff = calc_diff(logits_clean, ref_clean)
    try:
        torch.testing.assert_close(
            logits_clean,
            ref_clean,
            atol=atol,
            rtol=rtol,
            msg=lambda m: (
                f"{m}\nB={batch_size}, next_n={next_n}, avg_ctx={avg_ctx}, "
                f"epi={epi_dtype}, out={output_dtype}, subtile={num_epi_subtiles}"
            ),
        )
        assert diff < 0.02, (
            f"cosine diff {diff} > 0.02 (B={batch_size}, next_n={next_n}, avg_ctx={avg_ctx})"
        )
    except AssertionError:
        elem_abs = (logits_clean - ref_clean).abs()[valid]
        if elem_abs.numel() > 0:
            kernel_valid = logits_clean[valid]
            ref_valid = ref_clean[valid]
            print(
                f"[fp4-acc-probe] B={batch_size} next_n={next_n} "
                f"avg_ctx={avg_ctx} epi={epi_dtype} out={output_dtype} "
                f"subtile={num_epi_subtiles} -> "
                f"max_abs={elem_abs.max().item():.3e} "
                f"mean_abs={elem_abs.mean().item():.3e}"
            )
            print(
                f"[fp4-acc-probe] kernel: max={kernel_valid.abs().max().item():.3e} "
                f"mean={kernel_valid.abs().mean().item():.3e} "
                f"ref: max={ref_valid.abs().max().item():.3e} "
                f"mean={ref_valid.abs().mean().item():.3e}"
            )
            print(f"[fp4-acc-probe] kernel[0,:8]={logits_clean[0, :8].tolist()}")
            print(f"[fp4-acc-probe] ref[0,:8]   ={ref_clean[0, :8].tolist()}")
            print(f"[fp4-acc-probe] kernel[0,128:136]={logits_clean[0, 128:136].tolist()}")
            print(f"[fp4-acc-probe] ref[0,128:136]   ={ref_clean[0, 128:136].tolist()}")
            diff_abs = (logits_clean - ref_clean).abs()
            large_err = (diff_abs[0, :256] > 5.0).nonzero(as_tuple=True)[0]
            print(f"[fp4-acc-probe] num positions with abs_err>5.0 in 0..255: {len(large_err)}")
            if len(large_err) > 0:
                print(
                    f"[fp4-acc-probe] positions: {large_err.tolist()[:30]}"
                    f"{'...' if len(large_err) > 30 else ''}"
                )
                blk0 = (large_err < 128).sum().item()
                blk1 = ((large_err >= 128) & (large_err < 256)).sum().item()
                print(f"[fp4-acc-probe] err per KV block: blk0={blk0}/128 blk1={blk1}/128")
                mod32_buckets = torch.zeros(32, dtype=torch.int64)
                for p in large_err.tolist():
                    mod32_buckets[p % 32] += 1
                print(f"[fp4-acc-probe] err mod 32: {mod32_buckets.tolist()}")
                mod8_buckets = torch.zeros(8, dtype=torch.int64)
                for p in large_err.tolist():
                    mod8_buckets[p % 8] += 1
                print(f"[fp4-acc-probe] err mod 8: {mod8_buckets.tolist()}")
        raise


@skip_not_sm100
@pytest.mark.parametrize(
    "next_n,num_next_n_atoms,atom,num_heads,phys_block_kv,batch_size",
    _KERNEL_SPLIT_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits_kernel_split(
    next_n, num_next_n_atoms, atom, num_heads, phys_block_kv, batch_size
):
    """In-kernel next_n atom split matches the unsplit reference.

    phys_block_kv=128 with several atoms per sequence is where the KV/SF stage
    release raced the UMMA reading it, before that release moved to
    tcgen05.commit.
    """
    from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _atom_ctx_offsets

    torch.manual_seed(0)
    head_dim, avg_ctx, device = 128, 4096, "cuda"
    max_model_len = avg_ctx * 2
    context_lens = torch.randint(
        int(0.7 * avg_ctx), int(1.3 * avg_ctx) + 1, (batch_size,), dtype=torch.int32, device=device
    )
    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    num_total_blocks = num_blocks_per_seq.sum().item() + batch_size * 2
    block_table = torch.zeros(
        (batch_size, num_blocks_per_seq.max().item()), dtype=torch.int32, device=device
    )
    pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    offset = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = pool[offset : offset + n_blks]
        offset += n_blks

    q = torch.randn((batch_size, next_n, num_heads, head_dim), device=device, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device, dtype=torch.float32)
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    q_simulated = DSAVanillaIndexer.dequantize_fp4(
        q_packed, sf_q_packed, gran_k=32, use_packed_ue8m0=True
    ).view(batch_size, next_n, num_heads, head_dim)
    kv_fused, kv_simulated = kv_cache_cast_to_fp4(kv_cache)

    offsets_t = torch.tensor(
        _atom_ctx_offsets(next_n, num_next_n_atoms), dtype=torch.int32, device=device
    )
    atom_ctx = (context_lens.unsqueeze(1) - offsets_t).reshape(-1, 1)
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(atom_ctx, 64, deep_gemm.get_num_sms())

    ref = paged_mqa_logits(
        q_simulated.float(),
        kv_simulated.float(),
        weights,
        context_lens,
        context_lens,
        block_table,
        max_model_len,
    )
    logits = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        output_dtype=torch.bfloat16,
        num_next_n_atoms=num_next_n_atoms,
        atom=atom,
    )

    positions = torch.arange(max_model_len, device=device).unsqueeze(0)
    rows = torch.arange(batch_size * next_n, device=device)
    limits = (context_lens[rows // next_n] - next_n + rows % next_n).unsqueeze(1)
    mask = positions <= limits
    got = logits.float().masked_fill(~mask, 0)
    want = ref.float().masked_fill(~mask, 0)
    atol, rtol = ELEM_TOL[(torch.float32, torch.bfloat16)]
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
    assert calc_diff(got, want) < 0.02


# ---------------------------------------------------------------------------
# Block-meta emission (emit_block_meta — fused-GVR support).
# ---------------------------------------------------------------------------

_FLT_MAX_F32 = torch.finfo(torch.float32).max


def _enc_ordered_f32(t: torch.Tensor) -> torch.Tensor:
    """Order-preserving int encoding of fp32 (involution; also decodes)."""
    bits = t.float().contiguous().view(torch.int32)
    enc = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    return enc.view(torch.float32)


def _hit_agg_identities(num_rows: int, device) -> torch.Tensor:
    ident = torch.tensor([_FLT_MAX_F32, -_FLT_MAX_F32], dtype=torch.float32, device=device)
    enc = _enc_ordered_f32(ident)
    out = torch.zeros((num_rows, 4), dtype=torch.float32, device=device)
    out[:, 0] = enc[0]
    out[:, 1] = enc[1]
    return out.contiguous()


def _pack_hit_bitmap(
    pre_idx: torch.Tensor, batch_size: int, num_words: int, device
) -> torch.Tensor:
    """[B, num_words] int32; bit (pos % 32) of word (pos // 32) set per
    valid pre_idx entry — the kernel's hit test layout."""
    bitmap = torch.zeros((batch_size, num_words), dtype=torch.int64, device=device)
    for b in range(batch_size):
        idx = pre_idx[b].to(torch.int64).unique()
        idx = idx[(idx >= 0) & (idx < num_words * 32)]
        bitmap[b].scatter_add_(0, idx >> 5, torch.ones_like(idx) << (idx & 31))
    # int64 -> int32 with bit-31 wraparound (torch refuses the overflow).
    wrapped = bitmap & 0xFFFFFFFF
    wrapped = torch.where(wrapped >= 2**31, wrapped - 2**32, wrapped)
    return wrapped.to(torch.int32)


@skip_not_sm100
# 4224 = 33 blocks of 128 -> odd num_kv exercises WG1's OOB padding tile.
@pytest.mark.parametrize(
    "next_n,phys_block_kv,emit_hit_stats,batch_size,avg_ctx,fix_length",
    _BLOCK_META_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits_block_meta(
    next_n,
    phys_block_kv,
    emit_hit_stats,
    batch_size,
    avg_ctx,
    fix_length,
):
    """emit_block_meta correctness: block_max / hit_stats recomputed from
    the KERNEL'S OWN logits output (fp4 numerics differ from the torch
    reference logits, but the meta contract is defined on what the kernel
    stores). NaN-prefilled buffers prove no writes land outside
    [0, num_kv (+1 when odd)) per row."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLFP4PagedMQALogitsRunner

    torch.manual_seed(7)
    torch.cuda.manual_seed(7)
    num_heads, head_dim, top_k = 64, 128, 512
    max_model_len = max(avg_ctx * 2, 2048)
    device = "cuda"

    if fix_length:
        context_lens = torch.full((batch_size,), avg_ctx, dtype=torch.int32, device=device)
    else:
        lo = max(phys_block_kv, int(0.7 * avg_ctx))
        context_lens = torch.randint(
            lo, int(1.3 * avg_ctx) + 1, (batch_size,), dtype=torch.int32, device=device
        ).clamp(max=max_model_len)

    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    num_total_blocks = int(num_blocks_per_seq.sum().item()) + batch_size * 2
    max_blocks_per_seq = int(num_blocks_per_seq.max().item())
    block_table = torch.zeros((batch_size, max_blocks_per_seq), dtype=torch.int32, device=device)
    pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    off = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = pool[off : off + n_blks]
        off += n_blks

    q = torch.randn((batch_size, next_n, num_heads, head_dim), device=device, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device, dtype=torch.float32)

    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    remove_online_sf_transpose = phys_block_kv == 128
    kv_fused, _ = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )

    DG_METADATA_BLOCK_KV = 64
    num_sms = deep_gemm.get_num_sms()
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), DG_METADATA_BLOCK_KV, num_sms
    )

    # pre_idx per request within [0, ctx) -> packed bitmap.
    aligned_max_ctx = align(max_model_len, 256)
    nb_pad = aligned_max_ctx // 128
    pre_idx = torch.zeros((batch_size, top_k), dtype=torch.int32, device=device)
    for b in range(batch_size):
        pre_idx[b] = torch.randint(
            0, int(context_lens[b].item()), (top_k,), dtype=torch.int32, device=device
        )
    bitmap = _pack_hit_bitmap(pre_idx, batch_size, nb_pad * 4, device)

    # block_max: 4 warp-partial records per block; consumers fold. NaN
    # prefill proves write coverage is exactly [0, written_hi*4) per row.
    # hit_stats: per-row aggregate the kernel atomically merges into —
    # MUST be identity-initialized by the caller.
    nan = float("nan")
    block_max = torch.full(
        (batch_size * next_n, nb_pad * 4), nan, dtype=torch.float32, device=device
    )
    hit_stats = _hit_agg_identities(batch_size * next_n, device)

    meta_kwargs = dict(
        emit_block_meta=True,
        emit_hit_stats=emit_hit_stats,
        block_max_out=block_max,
    )
    if emit_hit_stats:
        meta_kwargs.update(hit_bitmap=bitmap, hit_stats_out=hit_stats)
    logits, bm, hs = CuteDSLFP4PagedMQALogitsRunner.forward(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        num_epi_subtiles=1,
        epi_dtype=torch.float32,
        output_dtype=torch.bfloat16,
        remove_online_sf_transpose=remove_online_sf_transpose,
        **meta_kwargs,
    )
    torch.cuda.synchronize()

    lf = logits.float()
    for row in range(batch_size * next_n):
        req = row // next_n
        ctx = int(context_lens[req].item())
        num_kv = ceil_div(ctx, 128)
        tag = f"row={row} req={req} ctx={ctx} next_n={next_n} pbk={phys_block_kv}"

        # Fold the kernel's 4 warp-partials per block (the consumer-side
        # contract); per-warp partials themselves depend on the TMEM
        # lane->row mapping and are not checked individually.
        bm_fold = bm[row].view(nb_pad, 4).amax(-1)

        # block_max reference from the kernel's own stored logits.
        padded = torch.full((nb_pad * 128,), -_FLT_MAX_F32, device=device)
        padded[:ctx] = lf[row, :ctx]
        ref_bmax = padded.view(nb_pad, 128).amax(-1)
        torch.testing.assert_close(
            bm_fold[:num_kv],
            ref_bmax[:num_kv],
            atol=0.0,
            rtol=0.0,
            msg=lambda m, tag=tag: f"block_max mismatch: {tag}\n{m}",
        )

        if emit_hit_stats:
            # Per-row hit aggregate reference (bitmap semantics: dedup +
            # pos < ctx). min/max slots are encoded (involution decodes).
            idx = pre_idx[req].to(torch.int64).unique()
            idx = idx[(idx >= 0) & (idx < ctx)]
            got_min = _enc_ordered_f32(hs[row, 0:1])[0]
            got_max = _enc_ordered_f32(hs[row, 1:2])[0]
            got_sum = hs[row, 2]
            got_cnt = hs[row, 3]
            if idx.numel() > 0:
                vals = lf[row, idx]
                assert got_min.item() == vals.min().item(), f"hit_min: {tag}"
                assert got_max.item() == vals.max().item(), f"hit_max: {tag}"
                # Atomic-add merge order vs torch sum order: fp slack.
                torch.testing.assert_close(
                    got_sum,
                    vals.sum(),
                    atol=1e-2,
                    rtol=1e-4,
                    msg=lambda m, tag=tag: f"hit_sum mismatch: {tag}\n{m}",
                )
                assert got_cnt.item() == float(idx.numel()), f"hit_cnt: {tag}"
            else:
                assert got_min.item() == _FLT_MAX_F32, f"identity min: {tag}"
                assert got_max.item() == -_FLT_MAX_F32, f"identity max: {tag}"
                assert got_cnt.item() == 0.0, f"identity cnt: {tag}"

        # Odd num_kv: WG1's OOB tile writes pure identities into block
        # slot num_kv (every lane invalid).
        written_hi = num_kv + (num_kv % 2)
        if written_hi > num_kv:
            assert bm_fold[num_kv].item() == -_FLT_MAX_F32, tag
        # No stray writes past the padding tile: NaN prefill intact.
        assert bm[row, written_hi * 4 :].isnan().all(), f"stray block_max write: {tag}"


@skip_not_sm100
# 4224 = 33 blocks of 128 -> odd num_kv exercises WG1's OOB padding tile.
@pytest.mark.parametrize(
    "next_n,phys_block_kv,packed,batch_size,avg_ctx,fix_length",
    _SEED_COUNTS_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits_seed_counts(
    next_n,
    phys_block_kv,
    packed,
    batch_size,
    avg_ctx,
    fix_length,
):
    """emit_seed_counts exactness: per-row counts of logits >= threshold
    recomputed from the KERNEL'S OWN logits output (the count contract is
    defined on post-conversion values, same as block_max). Thresholds are
    per-row quantiles of the row's own logits so each of the 3 counters
    lands in a different regime (loose/mid/tight)."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLFP4PagedMQALogitsRunner

    torch.manual_seed(11)
    torch.cuda.manual_seed(11)
    num_heads, head_dim = 64, 128
    max_model_len = max(avg_ctx * 2, 2048)
    device = "cuda"

    if fix_length:
        context_lens = torch.full((batch_size,), avg_ctx, dtype=torch.int32, device=device)
    else:
        lo = max(phys_block_kv, int(0.7 * avg_ctx))
        context_lens = torch.randint(
            lo, int(1.3 * avg_ctx) + 1, (batch_size,), dtype=torch.int32, device=device
        ).clamp(max=max_model_len)

    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    num_total_blocks = int(num_blocks_per_seq.sum().item()) + batch_size * 2
    max_blocks_per_seq = int(num_blocks_per_seq.max().item())
    block_table = torch.zeros((batch_size, max_blocks_per_seq), dtype=torch.int32, device=device)
    pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    off = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = pool[off : off + n_blks]
        off += n_blks

    q = torch.randn((batch_size, next_n, num_heads, head_dim), device=device, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device, dtype=torch.float32)

    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    remove_online_sf_transpose = phys_block_kv == 128
    kv_fused, _ = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )

    DG_METADATA_BLOCK_KV = 64
    num_sms = deep_gemm.get_num_sms()
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), DG_METADATA_BLOCK_KV, num_sms
    )

    aligned_max_ctx = align(max_model_len, 256)
    nb_pad = aligned_max_ctx // 128
    num_rows = batch_size * next_n

    # First pass without seed counts to harvest per-row logits for
    # threshold picking (post-conversion value domain).
    nan = float("nan")
    block_max = torch.full((num_rows, nb_pad * 4), nan, dtype=torch.float32, device=device)
    common = dict(
        num_epi_subtiles=1,
        epi_dtype=torch.float32,
        output_dtype=torch.bfloat16,
        remove_online_sf_transpose=remove_online_sf_transpose,
    )
    logits0, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        **common,
    )
    torch.cuda.synchronize()
    lf0 = logits0.float()

    seed_thr = torch.empty((num_rows, 3), dtype=torch.float32, device=device)
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        vals = lf0[row, :ctx]
        # Loose / mid / tight rungs; ties on exact stored values are the
        # point (>= must count them all).
        seed_thr[row, 0] = torch.quantile(vals, 0.10)
        seed_thr[row, 1] = torch.quantile(vals, 0.90)
        seed_thr[row, 2] = torch.quantile(vals, 0.998)

    seed_row = None
    seed_counts = None
    if packed:
        # Packed contract: one [rows, 8] fp32 seed row, lines at cols
        # 0..2, counts accumulate as fp32 at cols 3..5 (caller zeroes).
        seed_row = torch.zeros((num_rows, 8), dtype=torch.float32, device=device)
        seed_row[:, 0:3] = seed_thr
        thr_arg, counts_arg = seed_row, None
    else:
        seed_counts = torch.zeros((num_rows, 3), dtype=torch.int32, device=device)
        thr_arg, counts_arg = seed_thr, seed_counts
    block_max.fill_(nan)
    logits, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        emit_seed_counts=True,
        seed_thr=thr_arg,
        seed_counts_out=counts_arg,
        **common,
    )
    torch.cuda.synchronize()

    lf = logits.float()
    # compare valid prefixes only: past ctx the buffer is unwritten
    # allocator garbage and differs run-to-run
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        torch.testing.assert_close(lf[row, :ctx], lf0[row, :ctx], atol=0.0, rtol=0.0)
    if seed_row is not None:
        assert torch.equal(seed_row[:, 0:3], seed_thr), "lines clobbered"
        # col 6 carries the adaptive-skip pass count (lane0-accumulated
        # diagnostic; the top-k consumer reads it when block_max rides
        # along), so it is a legitimate output here - bounded by the
        # block-max record count. Only col 7 must stay untouched.
        assert (seed_row[:, 7] == 0).all(), "stray write past counts"
        nrec = block_max.shape[1]
        assert ((seed_row[:, 6] >= 0) & (seed_row[:, 6] <= nrec)).all(), (
            "adaptive-skip pass count out of range"
        )
        seed_counts = seed_row[:, 3:6].to(torch.int32)
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        tag = f"row={row} ctx={ctx} next_n={next_n} pbk={phys_block_kv}"
        ref = (lf[row, :ctx].unsqueeze(0) >= seed_thr[row].unsqueeze(1)).sum(-1)
        got = seed_counts[row].to(torch.int64)
        assert torch.equal(got.cpu(), ref.cpu().to(torch.int64)), (
            f"seed_counts mismatch: {tag} got={got.tolist()} ref={ref.tolist()}"
        )


@skip_not_sm100
@pytest.mark.parametrize(
    "next_n,phys_block_kv,cap_mode,batch_size,avg_ctx",
    _CAND_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits_cand(
    next_n,
    phys_block_kv,
    cap_mode,
    batch_size,
    avg_ctx,
):
    """emit_cand correctness: the unordered (value, index) pre-collect at
    t_0 must contain EXACTLY the set {i < ctx : logits[r, i] >= t_0} when
    it fits (void == 0), and degrade safely on overflow (void == 1, all
    written slots valid + unique, claimed and counts[0] still exact)."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLFP4PagedMQALogitsRunner

    torch.manual_seed(13)
    torch.cuda.manual_seed(13)
    num_heads, head_dim = 64, 128
    max_model_len = max(avg_ctx * 2, 2048)
    device = "cuda"

    context_lens = torch.full((batch_size,), avg_ctx, dtype=torch.int32, device=device)
    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    num_total_blocks = int(num_blocks_per_seq.sum().item()) + batch_size * 2
    max_blocks_per_seq = int(num_blocks_per_seq.max().item())
    block_table = torch.zeros((batch_size, max_blocks_per_seq), dtype=torch.int32, device=device)
    pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    off = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = pool[off : off + n_blks]
        off += n_blks

    q = torch.randn((batch_size, next_n, num_heads, head_dim), device=device, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device, dtype=torch.float32)
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    remove_online_sf_transpose = phys_block_kv == 128
    kv_fused, _ = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )
    DG_METADATA_BLOCK_KV = 64
    num_sms = deep_gemm.get_num_sms()
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), DG_METADATA_BLOCK_KV, num_sms
    )
    aligned_max_ctx = align(max_model_len, 256)
    nb_pad = aligned_max_ctx // 128
    num_rows = batch_size * next_n
    nan = float("nan")
    block_max = torch.full((num_rows, nb_pad * 4), nan, dtype=torch.float32, device=device)
    common = dict(
        num_epi_subtiles=1,
        epi_dtype=torch.float32,
        output_dtype=torch.bfloat16,
        remove_online_sf_transpose=remove_online_sf_transpose,
    )
    base_args = (
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
    )

    # Pass 1: harvest logits for threshold picking.
    logits0, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        *base_args,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        **common,
    )
    torch.cuda.synchronize()
    lf0 = logits0.float()

    seed_thr = torch.empty((num_rows, 3), dtype=torch.float32, device=device)
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        vals = lf0[row, :ctx]
        seed_thr[row, 0] = torch.quantile(vals, 0.90)  # t_0: ~10% of ctx
        seed_thr[row, 1] = torch.quantile(vals, 0.97)
        seed_thr[row, 2] = torch.quantile(vals, 0.998)

    # Window claiming over-claims by up to ~CAND_WIN per epilogue warp
    # touching the row (sentinel-filled tails); B=1 rows spread over many
    # CTAs, so roomy needs slack well beyond the ~410 true hits.
    cap = 4096 if cap_mode == "roomy" else 128
    seed_counts = torch.zeros((num_rows, 3), dtype=torch.int32, device=device)
    cand = torch.full((num_rows, cap * 2), -1, dtype=torch.int32, device=device)
    ctl = torch.zeros((num_rows, 2), dtype=torch.int32, device=device)
    block_max.fill_(nan)
    logits, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        *base_args,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        emit_seed_counts=True,
        seed_thr=seed_thr,
        seed_counts_out=seed_counts,
        emit_cand=True,
        cand_out=cand,
        cand_ctl_out=ctl,
        **common,
    )
    torch.cuda.synchronize()
    lf = logits.float()
    torch.testing.assert_close(lf, lf0, atol=0.0, rtol=0.0)

    pairs = cand.view(num_rows, cap, 2)
    vals_bits = pairs[..., 0]
    idxs = pairs[..., 1]
    vals = vals_bits.view(torch.float32)
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        t0 = seed_thr[row, 0]
        ref_mask = lf[row, :ctx] >= t0
        ref_count = int(ref_mask.sum())
        ref_idx = set(torch.nonzero(ref_mask, as_tuple=False).flatten().tolist())
        tag = f"row={row} ctx={ctx} cap={cap} ref={ref_count} mode={cap_mode}"
        claimed = int(ctl[row, 0])
        void = int(ctl[row, 1])
        # counts[0] is the exact count regardless of windows/overflow;
        # claimed >= true count (sentinel-padded window tails).
        assert int(seed_counts[row, 0]) == ref_count, f"counts0: {tag}"
        assert claimed >= ref_count, f"claimed < true count: {tag} got={claimed}"
        n_written = min(claimed, cap)
        got_idx = idxs[row, :n_written].long()
        live = got_idx >= 0
        got_list = got_idx[live].tolist()
        assert len(set(got_list)) == len(got_list), f"duplicate idx: {tag}"
        assert set(got_list).issubset(ref_idx), f"non-member idx: {tag}"
        # pair integrity on live entries: value word == stored logit bits.
        live_idx = got_idx[live]
        torch.testing.assert_close(
            vals[row, :n_written][live],
            lf[row, live_idx],
            atol=0.0,
            rtol=0.0,
            msg=lambda m, tag=tag: f"pair value mismatch: {tag}\n{m}",
        )
        if cap_mode == "roomy":
            assert void == 0, f"void set without overflow: {tag} claimed={claimed}"
            assert claimed <= cap, f"claimed past cap without void: {tag}"
            assert set(got_list) == ref_idx, f"set mismatch: {tag}"
            # every claimed slot is live or sentinel; unclaimed tail untouched
            assert bool((idxs[row, claimed:] == -1).all()), f"stray write: {tag}"
            assert int(live.sum()) == ref_count, f"live count: {tag}"
        else:
            assert ref_count > cap, f"test setup wants overflow: {tag}"
            assert void == 1, f"void not set on overflow: {tag}"


@skip_not_sm100
@pytest.mark.parametrize("phys_block_kv", [64, 128])
def test_cute_dsl_fp4_paged_mqa_logits_pdl_and_evict_ptx(tmp_path, phys_block_kv):
    """Verify FP4MQALogitsKernel emits griddepcontrol.launch_dependents only when use_pdl=True
    and emits L2::evict_first (0x12F0000000000000) on every KV TMA load in both TMA warps."""
    import re

    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.fp4_paged_mqa_logits import (
        FP4MQALogitsKernel,
    )

    block_kv, next_n, num_heads, head_dim = 128, 2, 64, 128
    n_tile = next_n * num_heads
    half_d = head_dim // 2
    num_sms = deep_gemm.get_num_sms()
    remove_online_sf_transpose = phys_block_kv == 128
    kv_row_bytes = phys_block_kv * (half_d + 4)

    def _compile_and_read_ptx(use_pdl: bool, subdir: str) -> str:
        dump_dir = tmp_path / subdir
        dump_dir.mkdir(parents=True, exist_ok=True)
        kernel = FP4MQALogitsKernel(
            block_kv=block_kv,
            phys_block_kv=phys_block_kv,
            num_heads=num_heads,
            head_dim=head_dim,
            next_n=next_n,
            num_sms=num_sms,
            num_epi_subtiles=1,
            epi_dtype=cutlass.Float32,
            output_dtype=cutlass.BFloat16,
            remove_online_sf_transpose=remove_online_sf_transpose,
            use_pdl=use_pdl,
        )
        kv_fake = cute.runtime.make_fake_tensor(
            cutlass.Uint8,
            (cute.sym_int(), kv_row_bytes),
            stride=(cute.sym_int64(), 1),
            assumed_align=16,
        )
        q_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8,
            (n_tile, half_d, cute.sym_int()),
            stride_order=(1, 0, 2),
            assumed_align=16,
        )
        sf_q_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (n_tile, cute.sym_int()), stride_order=(0, 1), assumed_align=16
        )
        w_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (n_tile, cute.sym_int()), stride_order=(0, 1), assumed_align=16
        )
        logits_fake = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (cute.sym_int(), cute.sym_int()),
            stride=(cute.sym_int64(), 1),
            assumed_align=16,
        )
        bt_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4
        )
        cl_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), stride_order=(0,), assumed_align=4
        )
        sm_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (num_sms + 1, 2), stride_order=(1, 0), assumed_align=4
        )
        fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        cute.compile(
            kernel,
            kv_fake,
            q_fake,
            sf_q_fake,
            w_fake,
            logits_fake,
            bt_fake,
            cl_fake,
            sm_fake,
            cutlass.Int32(1),
            cutlass.Int32(1),
            fake_stream,
            options=f"--enable-tvm-ffi --keep-ptx --dump-dir {dump_dir}",
        )
        ptx_files = sorted(dump_dir.glob("*.ptx"))
        assert len(ptx_files) == 1, f"expected 1 PTX file in {dump_dir}, got {ptx_files}"
        ptx = ptx_files[0].read_text()
        assert len(ptx) > 0
        return ptx

    ptx_pdl = _compile_and_read_ptx(use_pdl=True, subdir="pdl")
    ptx_no_pdl = _compile_and_read_ptx(use_pdl=False, subdir="no_pdl")

    assert "griddepcontrol.launch_dependents" in ptx_pdl
    assert "griddepcontrol.launch_dependents" not in ptx_no_pdl

    expected_evict_hints = 2 * (block_kv // phys_block_kv)
    evict_pat = r"mov\.b64\s+%rd\d+,\s*1364590687093260288;"
    assert len(re.findall(evict_pat, ptx_pdl)) == expected_evict_hints
    assert len(re.findall(evict_pat, ptx_no_pdl)) == expected_evict_hints


# ---------------------------------------------------------------------------
# Benchmarking entry point (run module directly).
# ---------------------------------------------------------------------------


def _bench_kineto(fn, kernel_names, num_tests: int = 30, flush_l2: bool = True):
    """Verbatim port of DeepGEMM's ``bench_kineto`` (suppress + barrier removed).

    See study-deepseek-v4/DeepGEMM/deep_gemm/testing/bench.py. Whitelist semantics:
    only events whose name contains ``kernel_names`` (str or tuple of str) are
    summed. Returns average kernel time in **seconds** (single value if
    ``kernel_names`` is a str, tuple if it's a tuple).
    """
    import os as _os

    assert isinstance(kernel_names, str) or isinstance(kernel_names, tuple)
    is_tuple = isinstance(kernel_names, tuple)

    # Skip when running under nsys / ncu / compute-sanitizer.
    if int(_os.environ.get("DG_USE_NVIDIA_TOOLS", 0)):
        return (1,) * len(kernel_names) if is_tuple else 1

    flush_l2_size = int(8e9 // 4)  # 8 GB / sizeof(int32)

    # Trigger any one-off auto-tune / compile prints outside the profiled region.
    fn()

    sched = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        schedule=sched,
        acc_events=True,
    )
    with profiler:
        for _ in range(2):  # cycle 0 = warmup (discarded); cycle 1 = active.
            for _ in range(num_tests):
                if flush_l2:
                    torch.empty(flush_l2_size, dtype=torch.int, device="cuda").zero_()
                fn()
            torch.cuda.synchronize()
            profiler.step()

    prof_lines = (
        profiler.key_averages()
        .table(sort_by="cuda_time_total", max_name_column_width=100)
        .split("\n")
    )
    name_tuple = (kernel_names,) if isinstance(kernel_names, str) else kernel_names
    for name in name_tuple:
        assert sum(name in line for line in prof_lines) <= 1, (
            f"Multiple matches for kernel '{name}' in profiler table:\n{prof_lines}"
        )

    units = {"ms": 1e3, "us": 1e6}
    kernel_times = []
    for name in name_tuple:
        total_time = 0.0
        total_num = 0
        for line in prof_lines:
            if name in line:
                time_str = line.split()[-2]
                num_str = line.split()[-1]
                for unit, scale in units.items():
                    if unit in time_str:
                        total_time += float(time_str.replace(unit, "")) / scale * int(num_str)
                        total_num += int(num_str)
                        break
        kernel_times.append(total_time / total_num if total_num > 0 else 0)

    return tuple(kernel_times) if is_tuple else kernel_times[0]


def _generate_bench_data(
    batch_size,
    context_len,
    next_n,
    num_heads=64,
    head_dim=128,
    block_kv=128,
    varlen=False,
    device="cuda",
):
    """Generate FP4 benchmark data.

    ``context_len`` is the max length. With ``varlen=False`` every sequence
    uses this exact length; with ``varlen=True`` per-sequence lengths are
    drawn uniformly from [min(2048, max), max].
    """
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    num_blocks_per_seq = (context_len + block_kv - 1) // block_kv

    if varlen:
        lo = min(2048, context_len)
        context_lens = torch.randint(
            lo, context_len + 1, (batch_size,), dtype=torch.int32, device=device
        )
        total_blocks = ((context_lens + block_kv - 1) // block_kv).sum().item()
        block_table = torch.zeros(
            (batch_size, num_blocks_per_seq), dtype=torch.int32, device=device
        )
        cursor = 0
        for i in range(batch_size):
            n_blks = (context_lens[i].item() + block_kv - 1) // block_kv
            block_table[i, :n_blks] = torch.arange(
                cursor, cursor + n_blks, dtype=torch.int32, device=device
            )
            cursor += n_blks
    else:
        total_blocks = batch_size * num_blocks_per_seq
        context_lens = torch.full((batch_size,), context_len, dtype=torch.int32, device=device)
        block_table = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(
            batch_size, num_blocks_per_seq
        )

    # Q: bf16 → FP4 (per-token, gran_k=32, packed UE8M0 SF).
    q_bf16 = torch.randn(
        batch_size, next_n, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q_bf16.view(-1, head_dim),
        use_ue8m0=True,
        gran_k=32,
        use_packed_ue8m0=True,
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)

    # KV: bf16 → FP4 fused [num_blocks, block_kv, 1, head_dim/2 + 4] uint8.
    kv_bf16 = torch.randn(total_blocks, block_kv, 1, head_dim, device=device, dtype=torch.bfloat16)
    kv_fused, _ = kv_cache_cast_to_fp4(kv_bf16)

    weights = torch.randn(batch_size * next_n, num_heads, device=device, dtype=torch.float32)

    return {
        "q_fp4": q_fp4,
        "sf_q": sf_q,
        "kv_fused": kv_fused,
        "weights": weights,
        "context_lens": context_lens,
        "block_table": block_table,
        "max_model_len": context_len,
        "total_blocks": total_blocks,
    }


def _choose_atom_split(batch, ctx, next_n, num_sms=148, split_kv_tokens=256, tie="max_na"):
    """Pick (num_atoms, atom_size) decomposition of next_n minimizing wave count;
    tie-break configurable via `tie`:
      - "max_na":  prefer LARGEST num_atoms = smallest atom = most SMs busy per
                   wave; pays HBM cost of num_atoms× KV re-reads.
      - "max_atom": prefer LARGEST atom = smallest num_atoms = least HBM cost;
                    may leave SMs idle when ntask < num_sms.

    Kernel natively supports atom ∈ {1, 2, 3}. For next_n not divisible by any
    of these (e.g. next_n=4), caller-side atom-split splits Q dim into
    num_atoms groups of atom_size each; KV is read num_atoms× (1× HBM cost
    per atom).

    Strategy:
      1. Enumerate (num_atoms, atom) with num_atoms * atom == next_n,
         atom ∈ {1, 2, 3}.
      2. Compute waves = ceil(B * num_atoms * ceil(ctx / split_kv) / num_sms).
      3. Pick min waves; tie-break per `tie` param.

    Returns (num_atoms, atom)."""
    cands = []
    for atom in (1, 2, 3):
        if next_n % atom == 0:
            na = next_n // atom
            ntask = batch * na * ((ctx + split_kv_tokens - 1) // split_kv_tokens)
            waves = (ntask + num_sms - 1) // num_sms
            cands.append((waves, na, atom))
    if tie == "max_na":
        cands.sort(key=lambda x: (x[0], -x[1]))  # min waves, then MAX na
    elif tie == "max_atom":
        cands.sort(key=lambda x: (x[0], x[1]))  # min waves, then MIN na (= max atom)
    else:
        raise ValueError(f"unknown tie={tie!r}; expected 'max_na' or 'max_atom'")
    _, na, atom = cands[0]
    return na, atom


def benchmark_fp4_paged_mqa_logits(
    batch_sizes,
    next_ns,
    context_lens,
    num_iterations=30,
    epi_dtype=torch.float32,
    output_dtype=torch.bfloat16,
    num_epi_subtiles=1,
    varlen=False,
    block_kv=128,
):
    """Benchmark CuTe DSL vs C++ DeepGEMM kernel time for FP4 paged MQA logits.

    Args:
        block_kv: physical block size (tokens per page). DSL scheduler always
            uses compute_block_kv=128; when block_kv < 128, the DSL kernel
            issues num_blocks_per_mma TMA copies per compute tile.
    """
    from tensorrt_llm.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    num_heads = 64
    head_dim = 128
    compute_block_kv = 128
    assert compute_block_kv % block_kv == 0, (
        f"compute_block_kv={compute_block_kv} must be divisible by block_kv={block_kv}"
    )
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    epi_str = str(epi_dtype).split(".")[-1]
    out_str = str(output_dtype).split(".")[-1]
    mode_str = "varlen" if varlen else "fix-len"
    print(
        f"epi_dtype={epi_str}  output_dtype={out_str}  "
        f"num_epi_subtiles={num_epi_subtiles}  mode={mode_str}  block_kv={block_kv}"
    )
    hdr = (
        f"{'batch':>5s} {'ctx':>7s} {'next_n':>6s} {'nblk':>7s} {'ntask':>6s} | "
        f"{'maxAtom':>7s} {'DSL(us)':>8s} | "
        f"{'maxNa':>5s} {'DSL(us)':>8s} {'max_atom/max_na':>15s} | "
        f"{'DG(us)':>8s} {'DG/DSL_max_atom':>15s} {'DG/DSL_max_na':>13s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for next_n in next_ns:
        for context_len in context_lens:
            for batch_size in batch_sizes:
                nblk = batch_size * ((context_len + block_kv - 1) // block_kv)
                SPLIT_KV_TOKENS = 256
                # Pick both atom-split strategies for A/B comparison:
                #   max_atom (baseline): min waves, tie-break max atom (least HBM)
                #   max_na (experimental): min waves, tie-break max num_atoms (more SMs busy)
                na_base, atom_base = _choose_atom_split(
                    batch_size,
                    context_len,
                    next_n,
                    num_sms=num_sms,
                    split_kv_tokens=SPLIT_KV_TOKENS,
                    tie="max_atom",
                )
                na_exp, atom_exp = _choose_atom_split(
                    batch_size,
                    context_len,
                    next_n,
                    num_sms=num_sms,
                    split_kv_tokens=SPLIT_KV_TOKENS,
                    tie="max_na",
                )
                # ntask reflects baseline pick (matches existing log conventions).
                ntask = (
                    batch_size * na_base * ((context_len + SPLIT_KV_TOKENS - 1) // SPLIT_KV_TOKENS)
                )

                data = _generate_bench_data(
                    batch_size,
                    context_len,
                    next_n,
                    num_heads,
                    head_dim,
                    block_kv,
                    varlen=varlen,
                )

                # Helper: reshape inputs per (na, atom). Returns dict of tensors.
                # `data`, `batch_size`, `num_heads`, `head_dim` bound via default
                # args for explicit early-binding (ruff F821 can't track deeply
                # nested closure captures).
                def _split(
                    na,
                    atom,
                    data=data,
                    batch_size=batch_size,
                    num_heads=num_heads,
                    head_dim=head_dim,
                ):
                    if na > 1:
                        return {
                            "q": data["q_fp4"].reshape(
                                batch_size * na, atom, num_heads, head_dim // 2
                            ),
                            "sf_q": data["sf_q"].reshape(batch_size * na, atom, num_heads),
                            "ctx_lens": data["context_lens"].repeat_interleave(na),
                            "block_table": data["block_table"].repeat_interleave(na, dim=0),
                        }
                    return {
                        "q": data["q_fp4"],
                        "sf_q": data["sf_q"],
                        "ctx_lens": data["context_lens"],
                        "block_table": data["block_table"],
                    }

                base_t = _split(na_base, atom_base)
                # Experimental only differs from baseline when strategies diverge.
                strats_diverge = (na_base, atom_base) != (na_exp, atom_exp)
                exp_t = _split(na_exp, atom_exp) if strats_diverge else base_t

                # DG metadata: same convention as the FP8 bench. SPLIT_KV =
                # block_kv * 4 must equal DSL's compute SPLIT_KV = 256, so
                # pass DG_METADATA_BLOCK_KV=64 regardless of phys block size.
                # 2D `(exp_B, 1)` context_lens gives num_next_n_atoms=1 — the
                # DSL kernel processes all real next_n positions in one atom.
                DG_METADATA_BLOCK_KV = 64
                dsl_schedule_meta_base = get_paged_mqa_logits_metadata(
                    base_t["ctx_lens"].unsqueeze(-1),
                    DG_METADATA_BLOCK_KV,
                    num_sms,
                )
                dsl_schedule_meta_exp = (
                    get_paged_mqa_logits_metadata(
                        exp_t["ctx_lens"].unsqueeze(-1),
                        DG_METADATA_BLOCK_KV,
                        num_sms,
                    )
                    if strats_diverge
                    else dsl_schedule_meta_base
                )

                def _make_dsl_fn(t, schedule_meta, data=data):
                    def dsl_fn(t=t, schedule_meta=schedule_meta, data=data):
                        torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
                            t["q"],
                            t["sf_q"],
                            data["kv_fused"],
                            data["weights"],
                            t["ctx_lens"],
                            t["block_table"],
                            schedule_meta,
                            data["max_model_len"],
                            num_epi_subtiles=num_epi_subtiles,
                            epi_dtype=epi_dtype,
                            output_dtype=output_dtype,
                        )

                    return dsl_fn

                # baseline (max_atom) and experimental (max_na) timing.
                base_us = (
                    _bench_kineto(
                        _make_dsl_fn(base_t, dsl_schedule_meta_base),
                        "kernel_cutlass_kernel",
                        num_iterations,
                    )
                    * 1e6
                )
                if strats_diverge:
                    exp_us = (
                        _bench_kineto(
                            _make_dsl_fn(exp_t, dsl_schedule_meta_exp),
                            "kernel_cutlass_kernel",
                            num_iterations,
                        )
                        * 1e6
                    )
                else:
                    exp_us = base_us
                strat_speedup = base_us / exp_us  # >1 = max_na faster

                dg_us = None
                try:
                    # 2D context_lens (B, next_n): for next_n>1 the wrapper
                    # computes num_next_n_atoms = next_n / next_n_atom_size.
                    dg_ctx_2d = data["context_lens"].unsqueeze(-1).expand(-1, next_n).contiguous()
                    dg_schedule_meta = get_paged_mqa_logits_metadata(
                        dg_ctx_2d, DG_METADATA_BLOCK_KV, num_sms
                    )

                    # DG expects q.scalar_type == kPackedFP4 (= torch::kInt8
                    # in DeepGEMM/csrc/utils/math.hpp:11). The DSL op accepts
                    # uint8; we only reinterpret bytes here (no copy).
                    q_fp4_dg = data["q_fp4"].view(torch.int8)

                    def dg_fn(data=data, dg_ctx_2d=dg_ctx_2d, q_fp4_dg=q_fp4_dg):
                        # DG receives Q as a (q_fp4, sf_q) tuple.
                        fp8_fp4_paged_mqa_logits(
                            (q_fp4_dg, data["sf_q"]),
                            data["kv_fused"],
                            data["weights"],
                            dg_ctx_2d,
                            data["block_table"],
                            dg_schedule_meta,
                            data["max_model_len"],
                            logits_dtype=output_dtype,
                        )

                    dg_us = _bench_kineto(dg_fn, "paged_mqa_logits", num_iterations) * 1e6
                except RuntimeError:
                    pass

                # DG vs both DSL variants for direct comparison.
                ratio_base_str = f"{dg_us / base_us:14.3f}x" if dg_us else "         N/A  "
                ratio_exp_str = f"{dg_us / exp_us:12.3f}x" if dg_us else "       N/A  "
                dg_str = f"{dg_us:7.1f}" if dg_us else "    N/A"
                base_lab = f"{na_base}/{atom_base}"
                exp_lab = f"{na_exp}/{atom_exp}"
                print(
                    f"{batch_size:5d} {context_len:7d} {next_n:6d} {nblk:7d} {ntask:6d} | "
                    f"{base_lab:>7s} {base_us:8.1f} | "
                    f"{exp_lab:>5s} {exp_us:8.1f} {strat_speedup:14.3f}x | "
                    f"{dg_str} {ratio_base_str} {ratio_exp_str}"
                )

                del data
                torch.cuda.empty_cache()
            print()


if __name__ == "__main__":
    import argparse

    DT_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

    parser = argparse.ArgumentParser(description="Benchmark CuTe DSL fp4_paged_mqa_logits kernel")
    parser.add_argument(
        "--batch_size",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        help="batch sizes (default: 1 32 128)",
    )
    parser.add_argument(
        "--next_n",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        help="next_n values (default: 1 2 3 4)",
    )
    parser.add_argument(
        "--context_len",
        type=int,
        nargs="+",
        default=[1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
        help="context lengths (default: 4096 8192 16384 32768 65536 131072)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=30,
        help="profiling iterations per active step (default: 30; bench_kineto runs "
        "an equal-size warmup step before the active step automatically)",
    )
    parser.add_argument(
        "--epi_dtype",
        type=str,
        default="fp32",
        choices=DT_MAP.keys(),
        help="epilogue compute dtype (default: fp32)",
    )
    parser.add_argument(
        "--output_dtype",
        type=str,
        default="bf16",
        choices=DT_MAP.keys(),
        help="output dtype (default: bf16, matches the unit test's enabled config)",
    )
    parser.add_argument(
        "--num_epi_subtiles",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="epilogue sub-tile count (default: 1)",
    )
    parser.add_argument(
        "--varlen",
        action="store_true",
        help="use varlen workload (per-seq lengths in [min(2048,max), max]); "
        "default is fix-length where all sequences use --context_len",
    )
    parser.add_argument(
        "--block_kv",
        type=int,
        default=64,
        choices=[32, 64, 128],
        help="physical block size / tokens per page (default: 64). "
        "DSL compute tile is always 128; when block_kv<128, DSL issues "
        "num_blocks_per_mma=128/block_kv TMA copies per compute tile.",
    )
    args = parser.parse_args()

    benchmark_fp4_paged_mqa_logits(
        batch_sizes=args.batch_size,
        next_ns=args.next_n,
        context_lens=args.context_len,
        num_iterations=args.repeat,
        epi_dtype=DT_MAP[args.epi_dtype],
        output_dtype=DT_MAP[args.output_dtype],
        num_epi_subtiles=args.num_epi_subtiles,
        varlen=args.varlen,
        block_kv=args.block_kv,
    )


@skip_not_sm100
@pytest.mark.parametrize(
    "next_n,phys_block_kv,cap_mode,batch_size,avg_ctx",
    _CAND_BUCKETED_CASES,
)
def test_cute_dsl_fp4_paged_mqa_logits_cand_bucketed(
    next_n,
    phys_block_kv,
    cap_mode,
    batch_size,
    avg_ctx,
):
    """emit_cand_bucketed (v5 SoA contract): three fixed segments with
    pad-free A/B prefixes and spill-to-looser, ctl {n0, void, n1, n2}
    with n1/n2 mirrored from the seed counters, C-window pads carrying
    score -inf / idx -1. All invariants recomputed from the kernel's
    own logits."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLFP4PagedMQALogitsRunner

    torch.manual_seed(23)
    torch.cuda.manual_seed(23)
    num_heads, head_dim = 64, 128
    max_model_len = max(avg_ctx * 2, 2048)
    device = "cuda"
    context_lens = torch.full((batch_size,), avg_ctx, dtype=torch.int32, device=device)
    num_blocks_per_seq = ceil_div_tensor(context_lens, phys_block_kv)
    num_total_blocks = int(num_blocks_per_seq.sum().item()) + batch_size * 2
    max_blocks_per_seq = int(num_blocks_per_seq.max().item())
    block_table = torch.zeros((batch_size, max_blocks_per_seq), dtype=torch.int32, device=device)
    pool = torch.randperm(num_total_blocks, device=device, dtype=torch.int32)
    off = 0
    for i, n_blks in enumerate(num_blocks_per_seq.tolist()):
        block_table[i, :n_blks] = pool[off : off + n_blks]
        off += n_blks
    q = torch.randn((batch_size, next_n, num_heads, head_dim), device=device, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        (num_total_blocks, phys_block_kv, 1, head_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device, dtype=torch.float32)
    q_packed, sf_q_packed = DSAVanillaIndexer.quantize_fp4(
        q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    q_fp4 = q_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2)
    sf_q = sf_q_packed.view(torch.int32).view(batch_size, next_n, num_heads)
    remove_online_sf_transpose = phys_block_kv == 128
    kv_fused, _ = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )
    DG_METADATA_BLOCK_KV = 64
    num_sms = deep_gemm.get_num_sms()
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), DG_METADATA_BLOCK_KV, num_sms
    )
    aligned_max_ctx = align(max_model_len, 256)
    nb_pad = aligned_max_ctx // 128
    num_rows = batch_size * next_n
    nan = float("nan")
    block_max = torch.full((num_rows, nb_pad * 4), nan, dtype=torch.float32, device=device)
    common = dict(
        num_epi_subtiles=1,
        epi_dtype=torch.float32,
        output_dtype=torch.bfloat16,
        remove_online_sf_transpose=remove_online_sf_transpose,
    )
    logits0, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        **common,
    )
    torch.cuda.synchronize()
    lf0 = logits0.float()
    seed_row = torch.zeros((num_rows, 8), dtype=torch.float32, device=device)
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        vals = lf0[row, :ctx]
        seed_row[row, 0] = torch.quantile(vals, 0.60)
        seed_row[row, 1] = torch.quantile(vals, 0.90)
        seed_row[row, 2] = torch.quantile(vals, 0.99)
    # segment caps: roomy fits everything; tight forces A/B spill and a
    # C-window void
    if cap_mode == "roomy":
        segA, capC = 2048, 4096
    else:
        segA, capC = 32, 128
    W = 2 * segA + capC
    cand_vals = torch.full((num_rows, W), nan, dtype=torch.float32, device=device)
    cand_idx = torch.full((num_rows, W), -7, dtype=torch.int32, device=device)
    cand_ctl = torch.zeros((num_rows, 4), dtype=torch.int32, device=device)
    cand_cur = torch.zeros((num_rows, 4), dtype=torch.int32, device=device)
    block_max.fill_(nan)
    logits, _, _ = CuteDSLFP4PagedMQALogitsRunner.forward(
        q_fp4,
        sf_q,
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        emit_block_meta=True,
        emit_hit_stats=False,
        block_max_out=block_max,
        emit_seed_counts=True,
        seed_thr=seed_row,
        emit_cand_bucketed=True,
        accept_cap=segA,
        cand_out=cand_vals,
        cand_idx_out=cand_idx,
        cand_ctl_out=cand_ctl,
        cand_cur_out=cand_cur,
        **common,
    )
    torch.cuda.synchronize()
    lf = logits.float()
    for row in range(num_rows):
        ctx = int(context_lens[row // next_n].item())
        t0, t1, t2 = (float(seed_row[row, j]) for j in range(3))
        v = lf[row, :ctx]
        n0_ref = int((v >= t0).sum())
        n1_ref = int((v >= t1).sum())
        n2_ref = int((v >= t2).sum())
        n0c, voidc, n1c, n2c = (int(cand_ctl[row, j]) for j in range(4))
        tag = f"row={row} caps=({segA},{capC}) refs=({n0_ref},{n1_ref},{n2_ref})"
        assert n1c == n1_ref and n2c == n2_ref, f"n1/n2 mismatch {tag} got {n1c},{n2c}"
        curA, curB, curC = (int(cand_cur[row, j]) for j in range(3))
        lenA = min(n2_ref, segA)
        lenB = min(n1_ref - n2_ref + max(n2_ref - segA, 0), segA)
        assert min(curA, segA) >= lenA or curA == n2_ref, f"curA {curA} {tag}"
        # A prefix: pad-free, every entry >= t2, positions valid + unique
        pa = cand_idx[row, :lenA]
        va = cand_vals[row, :lenA]
        assert (pa >= 0).all() and (pa < ctx).all(), f"A idx {tag}"
        assert (va >= t2).all(), f"A vals {tag}"
        got_a = lf[row, pa.long()]
        torch.testing.assert_close(got_a, va, atol=0.0, rtol=0.0)
        # B prefix: pad-free, [t1, t2) or A-spill (>= t2)
        pb = cand_idx[row, segA : segA + lenB]
        vb = cand_vals[row, segA : segA + lenB]
        assert (pb >= 0).all() and (pb < ctx).all(), f"B idx {tag}"
        assert (vb >= t1).all(), f"B vals {tag}"
        torch.testing.assert_close(lf[row, pb.long()], vb, atol=0.0, rtol=0.0)
        if voidc == 0:
            # full coverage: union of live entries == the >= t0 set
            lenC = n0c - lenA - lenB
            pc = cand_idx[row, 2 * segA : 2 * segA + lenC]
            vc = cand_vals[row, 2 * segA : 2 * segA + lenC]
            live = pc >= 0
            assert (vc[live] >= t0).all(), f"C vals {tag}"
            # pads carry -FLT_MAX (never ranks; the emu uses -inf, the
            # kernel the finite sentinel - both satisfy the contract)
            assert (vc[~live] <= -3e38).all(), f"C pads {tag}"
            allp = torch.cat([pa, pb, pc[live]])
            assert allp.unique().numel() == allp.numel() == n0_ref, (
                f"coverage {tag}: {allp.unique().numel()} vs {n0_ref}"
            )
        else:
            assert cap_mode == "tight", f"unexpected void {tag}"
    if cap_mode == "tight":
        assert int(cand_ctl[:, 1].sum()) > 0, "tight caps never voided"


@skip_not_sm100
@pytest.mark.parametrize("batch_size, avg_ctx", [(1, 3001), (25, 6000)])
def test_cute_dsl_fp4_paged_mqa_logits_split_rows_match_deepgemm(batch_size, avg_ctx):
    """Six 32-head queries per request, run as three 64-head rows, give DeepGEMM's next_n=6 logits."""
    page, next_n, heads = 64, 6, 32
    gen = torch.Generator(device="cuda").manual_seed(batch_size)
    context_lens = torch.randint(
        int(0.85 * avg_ctx),
        int(1.15 * avg_ctx),
        (batch_size,),
        generator=gen,
        device="cuda",
        dtype=torch.int32,
    )
    blocks = ceil_div_tensor(context_lens, page)
    total = int(blocks.sum().item()) + 2 * batch_size
    block_table = torch.zeros(
        (batch_size, int(blocks.max().item())), dtype=torch.int32, device="cuda"
    )
    pool = torch.randperm(total, generator=gen, device="cuda").to(torch.int32)
    offset = 0
    for i, n in enumerate(blocks.tolist()):
        block_table[i, :n] = pool[offset : offset + n]
        offset += n
    # Every FP4 code and UE8M0 scales around 1.
    data = torch.randint(
        0, 256, (total, page * 64), generator=gen, device="cuda", dtype=torch.uint8
    )
    scales = torch.randint(
        118, 137, (total, page * 4), generator=gen, device="cuda", dtype=torch.uint8
    )
    kv = torch.cat([data, scales], dim=1).view(total, page, 1, 68)
    q = torch.randint(
        0, 256, (batch_size, next_n, heads, 64), generator=gen, device="cuda", dtype=torch.uint8
    )
    sf_q = (
        torch.randint(
            118,
            137,
            (batch_size, next_n, heads, 4),
            generator=gen,
            device="cuda",
            dtype=torch.uint8,
        )
        .view(torch.int32)
        .view(batch_size, next_n, heads)
    )
    weights = torch.randn((batch_size * next_n, heads), generator=gen, device="cuda")
    row_lens = torch.stack([context_lens - next_n + j + 1 for j in range(next_n)], dim=1).to(
        torch.int32
    )
    max_ctx = int(context_lens.max().item())
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    ref = deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.view(torch.int8), sf_q),
        kv,
        weights,
        row_lens,
        block_table,
        deep_gemm.get_paged_mqa_logits_metadata(row_lens, page, num_sms),
        max_ctx,
    )
    rows = next_n * heads // 64
    # The CSA2 indexer passes each request's first-row page table: a strided view.
    row_tables = block_table.unsqueeze(1).expand(-1, next_n, -1).contiguous()
    got = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
        q.view(batch_size, rows, 64, 64),
        sf_q.view(batch_size, rows, 64),
        kv,
        weights.view(batch_size * rows, 64),
        context_lens,
        row_tables[:, 0],
        deep_gemm.get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), page, num_sms),
        max_ctx,
        row_heads=heads,
    )
    valid = torch.arange(max_ctx, device="cuda")[None, :] < row_lens.flatten()[:, None]
    assert torch.equal(
        got[:, :max_ctx][valid].view(torch.int32), ref[:, :max_ctx][valid].view(torch.int32)
    )


@skip_not_sm100
@pytest.mark.parametrize("context_len", [3, 129, 257])
@pytest.mark.parametrize("phys_block_kv", [32, 128])
def test_cute_dsl_fp4_paged_mqa_logits_short_context(context_len, phys_block_kv):
    """Check causal valid logits for short contexts and partial KV tiles."""
    torch.manual_seed(42)
    batch_size, next_n, num_heads, head_dim = 2, 3, 64, 128
    max_model_len = 2048
    device = "cuda"
    context_lens = torch.tensor([next_n, context_len], dtype=torch.int32, device=device)
    blocks_per_seq = ceil_div(context_len, phys_block_kv)
    num_blocks = batch_size * blocks_per_seq
    block_table = torch.randperm(num_blocks, dtype=torch.int32, device=device).reshape(
        batch_size, blocks_per_seq
    )
    query = torch.randn(
        (batch_size, next_n, num_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    kv_cache = torch.randn(
        (num_blocks, phys_block_kv, 1, head_dim), dtype=torch.bfloat16, device=device
    )
    weights = torch.randn((batch_size * next_n, num_heads), device=device)
    query_packed, query_scales = DSAVanillaIndexer.quantize_fp4(
        query.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True
    )
    query_dequantized = DSAVanillaIndexer.dequantize_fp4(
        query_packed, query_scales, gran_k=32, use_packed_ue8m0=True
    ).view(batch_size, next_n, num_heads, head_dim)
    remove_online_sf_transpose = phys_block_kv == 128
    kv_fused, kv_dequantized = kv_cache_cast_to_fp4(
        kv_cache, remove_online_sf_transpose=remove_online_sf_transpose
    )
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.unsqueeze(-1), 64, deep_gemm.get_num_sms()
    )
    expected = paged_mqa_logits(
        query_dequantized.float(),
        kv_dequantized.float(),
        weights,
        context_lens,
        context_lens,
        block_table,
        max_model_len,
    )

    logits = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
        query_packed.view(torch.uint8).view(batch_size, next_n, num_heads, head_dim // 2),
        query_scales.view(torch.int32).view(batch_size, next_n, num_heads),
        kv_fused,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_model_len,
        epi_dtype=torch.float32,
        output_dtype=torch.float32,
        remove_online_sf_transpose=remove_online_sf_transpose,
    )

    row_indices = torch.arange(batch_size * next_n, device=device)
    causal_limits = context_lens[row_indices // next_n] - next_n + row_indices % next_n
    valid = torch.arange(max_model_len, device=device).unsqueeze(0) <= causal_limits.unsqueeze(1)
    assert logits.shape == expected.shape
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits[valid]).all()
    atol, rtol = ELEM_TOL[(torch.float32, torch.float32)]
    torch.testing.assert_close(logits[valid], expected[valid], atol=atol, rtol=rtol)

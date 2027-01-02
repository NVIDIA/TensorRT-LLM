# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU cluster-size policy tests and SM107 GPU tests for cluster_radix_topk_decode."""

from __future__ import annotations

import contextlib
from unittest.mock import patch

import pytest
import torch
from cutlass.base_dsl.common import DSLRuntimeError

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    cute_dsl_radix_topk_decode as topk_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    TOP_K,
    CompiledClusterRadixTopkDecode,
    build_cluster,
    build_cluster_variants,
    cluster_radix_topk_decode,
    reachable_cluster_sizes,
    resolve_compiled_cluster,
    select_cluster_size,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

_IS_SM10X = torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 3), (10, 7))
_requires_sm107 = pytest.mark.skipif(
    not _IS_SM10X, reason="cluster_radix_topk_decode GPU tests require SM103 or SM107"
)
_PAD_KEY = 0xFF7FFFFF


@pytest.mark.cpu_only
def test_cluster_size_policy_and_resolution() -> None:
    """Cluster-size selection, reachability, mapping resolution and non-portable fallback."""
    cases = [
        (4, 1048584, 212, (8, 16, 32), 32),
        (4, 1048584, 152, (8, 16, 32), 16),
        (8, 1048584, 152, (8, 16, 32), 16),
        (16, 1048584, 152, (8, 16, 32), 8),
        (4, 131072, 212, (8, 16, 32), 16),
        (4, 32768, 212, (8, 16, 32), 8),
        (8, 780000, 212, (8, 16, 32), 16),
        (16, 1048584, 212, (8, 16, 32), 8),
        (4, 780000, 212, (8, 16), 16),
        (0, 1048584, 212, (8, 16, 32), 8),
        (20, 1048584, 152, (8, 16, 32), 8),
        (80, 1048584, 152, (8, 16, 32), 8),
        (256, 1048584, 152, (8, 16, 32), 8),
    ]
    for rows, width, sm_count, available, expected in cases:
        assert select_cluster_size(rows, width, sm_count, available) == expected

    assert reachable_cluster_sizes((4, 8, 16, 32, 64), 32768, 212, (8, 16, 32)) == (8,)
    assert reachable_cluster_sizes((4, 8, 16, 32, 64), 131072, 212, (8, 16, 32)) == (8, 16)
    assert reachable_cluster_sizes((4, 8, 16, 32, 64), 1048584, 212, (8, 16, 32)) == (8, 16, 32)
    assert reachable_cluster_sizes((4, 8, 16, 32, 64), 1048584, 152, (8, 16, 32)) == (8, 16)
    assert reachable_cluster_sizes(tuple(range(4, 81, 4)), 1048584, 152, (8, 16, 32)) == (8, 16)
    assert reachable_cluster_sizes(tuple(range(4, 257, 4)), 1048584, 152, (8, 16, 32)) == (8, 16)

    def _fake(cluster: int) -> CompiledClusterRadixTopkDecode:
        return CompiledClusterRadixTopkDecode(
            launch=object(),
            device_id=0,
            next_n=4,
            cluster=cluster,
            threads=512,
            unroll=2,
            pipe=True,
            min_blocks=0,
            use_pdl=True,
            sm_count=212,
        )

    variants = {c: _fake(c) for c in (8, 16, 32)}
    assert resolve_compiled_cluster(variants[16], 64, 1048584) is variants[16]
    assert resolve_compiled_cluster(variants, 4, 780000) is variants[32]
    assert resolve_compiled_cluster(variants, 8, 780000) is variants[16]
    assert resolve_compiled_cluster(variants, 16, 780000) is variants[8]
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_compiled_cluster({}, 4, 780000)

    built: list[int] = []

    def _fake_build(device_id, *, cluster, **kwargs):
        built.append(cluster)
        if cluster == 32:
            raise RuntimeError("cluster size 32 unsupported")
        return _fake(cluster)

    with patch.object(topk_mod, "build_cluster", side_effect=_fake_build):
        got = build_cluster_variants(0, clusters=(8, 16, 32))
    assert built == [8, 16, 32] and sorted(got) == [8, 16]


@pytest.mark.cpu_only
def test_build_cluster_handles_unsupported_cluster_compile_error() -> None:
    """Non-portable cluster-shape compile errors map to RuntimeError."""
    cluster_err = DSLRuntimeError(
        "IR verification failed: cluster shape must contain at most 30 CTAs."
    )

    with (
        patch.dict(topk_mod._CLUSTER_COMPILED, {}, clear=True),
        patch.object(topk_mod.torch.cuda, "device", return_value=contextlib.nullcontext()),
        patch.object(topk_mod.cute, "compile", side_effect=cluster_err),
    ):
        with pytest.raises(RuntimeError, match="not supported") as exc_info:
            build_cluster(0, next_n=4, cluster=32)
        assert exc_info.value.__cause__ is cluster_err

        with pytest.raises(RuntimeError, match="no requested cluster size"):
            build_cluster_variants(0, next_n=4, clusters=(32,))


@pytest.mark.cpu_only
@pytest.mark.parametrize("cause_attr", ["cause", "__cause__"])
def test_build_cluster_handles_explicit_cause_cluster_compile_error(cause_attr: str) -> None:
    """Cluster CTA-limit diagnostics linked via cause or __cause__ map to RuntimeError."""
    outer_err = DSLRuntimeError("IR verification failed: internal compiler wrapper.")
    inner_err = RuntimeError("cluster shape must contain at most 30 CTAs.")
    assert "cluster shape" not in str(outer_err).lower()
    setattr(outer_err, cause_attr, inner_err)

    with (
        patch.dict(topk_mod._CLUSTER_COMPILED, {}, clear=True),
        patch.object(topk_mod.torch.cuda, "device", return_value=contextlib.nullcontext()),
        patch.object(topk_mod.cute, "compile", side_effect=outer_err),
    ):
        with pytest.raises(RuntimeError, match="not supported") as exc_info:
            build_cluster(0, next_n=4, cluster=32)
        assert exc_info.value.__cause__ is outer_err


@pytest.mark.cpu_only
def test_build_cluster_propagates_unrelated_and_portable_compile_errors() -> None:
    """Unrelated non-portable compile errors and portable compile errors propagate untouched."""
    cluster_err = DSLRuntimeError(
        "IR verification failed: cluster shape must contain at most 30 CTAs."
    )
    other_err = DSLRuntimeError("IR verification failed: operand type mismatch.")
    layout_err = DSLRuntimeError("IR verification failed: cluster shape does not match CTA layout.")

    def _raise_other_in_cluster_except_context(*args, **kwargs):
        try:
            raise cluster_err
        except DSLRuntimeError:
            raise other_err

    with (
        patch.dict(topk_mod._CLUSTER_COMPILED, {}, clear=True),
        patch.object(topk_mod.torch.cuda, "device", return_value=contextlib.nullcontext()),
    ):
        with patch.object(topk_mod.cute, "compile", side_effect=other_err):
            with pytest.raises(DSLRuntimeError) as exc_info:
                build_cluster(0, next_n=4, cluster=32)
            assert exc_info.value is other_err

        with patch.object(topk_mod.cute, "compile", side_effect=layout_err):
            with pytest.raises(DSLRuntimeError) as exc_info:
                build_cluster(0, next_n=4, cluster=32)
            assert exc_info.value is layout_err

        with patch.object(
            topk_mod.cute, "compile", side_effect=_raise_other_in_cluster_except_context
        ):
            with pytest.raises(DSLRuntimeError) as exc_info:
                build_cluster(0, next_n=4, cluster=32)
            assert exc_info.value is other_err
            assert exc_info.value.__context__ is cluster_err

            with pytest.raises(DSLRuntimeError) as exc_info:
                build_cluster_variants(0, next_n=4, clusters=(32,))
            assert exc_info.value is other_err

        with patch.object(topk_mod.cute, "compile", side_effect=cluster_err):
            with pytest.raises(DSLRuntimeError) as exc_info:
                build_cluster(0, next_n=4, cluster=8)
            assert exc_info.value is cluster_err


def _build_or_skip_cluster(device_id: int, *, next_n: int, cluster: int):
    try:
        return build_cluster(device_id, next_n=next_n, cluster=cluster)
    except RuntimeError as exc:
        if cluster > 8 and "not supported" in str(exc):
            pytest.skip(str(exc))
        raise


def _keys(logits: torch.Tensor, row: int, selection: torch.Tensor) -> torch.Tensor:
    col = selection[selection >= 0].long()
    assert col.unique().numel() == col.numel()
    bits = logits[row, col].view(torch.int32).long() & 0xFFFFFFFF
    keys = torch.where(bits >= 0x80000000, bits, (~bits) & 0x7FFFFFFF)
    pads = torch.full((TOP_K - col.numel(),), _PAD_KEY, device=logits.device, dtype=torch.int64)
    return torch.cat((keys, pads)).sort().values


def _check_against_reference(
    logits: torch.Tensor,
    lengths: list[int],
    output: torch.Tensor,
    reference: torch.Tensor,
    next_n: int,
) -> None:
    for row in range(logits.shape[0]):
        end = max(0, min(logits.shape[1], lengths[row // next_n] - next_n + row % next_n + 1))
        count = int((output[row] >= 0).sum())
        assert bool((output[row, :count] >= 0).all()), "valid columns must form a prefix"
        assert bool((output[row, count:] == -1).all()), "-1 must fill the suffix"
        assert bool((output[row, :count] < end).all()), "selected column past causal end"
        assert torch.equal(_keys(logits, row, output[row]), _keys(logits, row, reference[row]))


def _fill_scores(
    logits: torch.Tensor, lengths: list[int], next_n: int, seed: int, kind: str
) -> None:
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits.fill_(1.0e30)
    width = logits.shape[1]
    for row in range(logits.shape[0]):
        end = max(0, min(width, lengths[row // next_n] - next_n + row % next_n + 1))
        if not end:
            continue
        if kind == "ties":
            vals = torch.randint(0, 16, (end,), generator=g, device="cuda").float()
        else:
            vals = torch.randn(end, generator=g, device="cuda")
        if kind == "negnan" and row % 4 == 0 and end > 8:
            vals[5] = torch.tensor([-0x400000], dtype=torch.int32).view(torch.float32).item()
        logits[row, :end] = vals


@_requires_sm107
@pytest.mark.parametrize(
    "cell",
    cluster_radix_topk_decode.CELLS,
    ids=[c.why[:52] for c in cluster_radix_topk_decode.CELLS],
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    spec = cell.spec
    next_n, batch, width, cluster = spec["next_n"], spec["batch"], spec["width"], spec["cluster"]
    compiled = _build_or_skip_cluster(torch.cuda.current_device(), next_n=next_n, cluster=cluster)
    rows = batch * next_n
    logits = torch.empty((rows, width), dtype=torch.float32, device="cuda")
    output = torch.full((rows, TOP_K), -7, dtype=torch.int32, device="cuda")
    aux_i = torch.empty((rows, 10, TOP_K), dtype=torch.int32, device="cuda")
    aux_l = torch.empty((rows, 10, TOP_K), dtype=torch.float32, device="cuda")
    edges = [next_n, 2048, 2049, min(32769, width), width - 1, width]
    kind = spec.get("scores", "ordinary")
    certifying(cluster_radix_topk_decode)
    if batch == 1:
        length_sweeps = [[edge] for edge in (next_n, 2049, width - 1, width)]
    else:
        length_sweeps = [[edges[b % len(edges)] for b in range(batch)]]
    for sweep_idx, lengths in enumerate(length_sweeps):
        lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        output.fill_(-7)
        _fill_scores(logits, lengths, next_n, cell.seed_base() + sweep_idx, kind)
        got = cluster_radix_topk_decode(logits, lens, output, aux_i, aux_l, compiled=compiled)
        assert got is output
        ref = cluster_radix_topk_decode.reference(
            logits, lens, output, aux_i, aux_l, compiled=compiled
        )
        _check_against_reference(logits, lengths, output, ref, next_n)


@_requires_sm107
def test_guard_refuses_invalid_inputs() -> None:
    compiled = build_cluster(torch.cuda.current_device(), next_n=4, cluster=8)
    logits = torch.zeros((4, 16384), dtype=torch.float32, device="cuda")
    output = torch.empty((4, TOP_K), dtype=torch.int32, device="cuda")
    aux_i = torch.empty((4, 10, TOP_K), dtype=torch.int32, device="cuda")
    aux_l = torch.empty((4, 10, TOP_K), dtype=torch.float32, device="cuda")
    lens = torch.tensor([16384], dtype=torch.int32, device="cuda")
    with validating(cluster_radix_topk_decode):
        with pytest.raises(ValueError, match="float32"):
            cluster_radix_topk_decode(logits.half(), lens, output, aux_i, aux_l, compiled=compiled)
        with pytest.raises(ValueError, match="scratch"):
            cluster_radix_topk_decode(
                logits, lens, output, aux_i.flatten()[: 4 * 8 * TOP_K - 1], aux_l, compiled=compiled
            )
        with pytest.raises(ValueError, match="seq_lens"):
            cluster_radix_topk_decode(
                logits,
                torch.tensor([16385], dtype=torch.int32, device="cuda"),
                output,
                aux_i,
                aux_l,
                compiled=compiled,
            )


@_requires_sm107
@pytest.mark.parametrize("batch", [20, 32, 64])
def test_verify_large_batch_up_to_256_rows_cluster8(batch: int) -> None:
    """DSpark next_n=4 with batch up to MAX_REQUESTS (256 rows) runs the cluster=8 kernel on long width."""
    dev = torch.cuda.current_device()
    compiled = build_cluster(dev, next_n=4, cluster=8)
    next_n, width = 4, 262144
    rows = batch * next_n
    logits = torch.empty((rows, width), dtype=torch.float32, device="cuda")
    output = torch.full((rows, TOP_K), -7, dtype=torch.int32, device="cuda")
    aux_i = torch.empty((rows, 10, TOP_K), dtype=torch.int32, device="cuda")
    aux_l = torch.empty((rows, 10, TOP_K), dtype=torch.float32, device="cuda")
    edges = [4, 2048, 2049, 8192, 65536, width - 1, width]
    lengths = [edges[b % len(edges)] for b in range(batch)]
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    assert topk_mod._cluster_call_runs(
        logits,
        lens,
        output,
        aux_i,
        aux_l,
        next_n=next_n,
        device_id=dev,
        sm_count=compiled.sm_count,
    )
    _fill_scores(logits, lengths, next_n, 202604 + batch, "ordinary")
    cluster_radix_topk_decode(logits, lens, output, aux_i, aux_l, compiled=compiled)
    ref = cluster_radix_topk_decode.reference(logits, lens, output, aux_i, aux_l, compiled=compiled)
    _check_against_reference(logits, lengths, output, ref, next_n)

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
"""Unit tests for the byte-exact weight manifest (`weight_manifest.py`).

The corruption-injection tests pin the contract the ModelExpress qualification
harness relies on: a single flipped bit fails the comparison and names exactly
the affected tensor, and the manifest is strictly stronger than
`torch.testing.assert_close(rtol=0, atol=0, equal_nan=True)` because it
distinguishes signed zeros and NaN payloads.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.weight_sharing import (
    WEIGHT_MANIFEST_DIR_ENV,
    WEIGHT_MANIFEST_FILE_PATTERN,
    WEIGHT_MANIFEST_FORMAT_VERSION,
    WEIGHT_MANIFEST_ROLE_ENV,
    SkippedTensor,
    build_weight_manifest,
    canonical_tensor_bytes,
    compare_weight_manifests,
    load_weight_manifest,
    manifest_file_name,
    maybe_write_weight_manifest,
    serialize_weight_manifest,
    write_weight_manifest,
)
from tensorrt_llm._torch.weight_sharing import weight_manifest as weight_manifest_mod
from tensorrt_llm._torch.weight_sharing.source_identity import _canonical_hash

# CPU tests carry `pytest.mark.cpu_only` individually so the CUDA test below stays
# eligible for GPU stages (which run with `-m "not cpu_only"`).

# Phrases the MX E2E harness treats as receiver failure markers; manifest log
# lines and reports must never contain them.
_FAILURE_MARKERS = (
    "falling back to disk",
    "partial fallback",
    "size mismatch",
    "still missing",
    "mx p2p transfer failed",
)


class _TwoTensorModule(nn.Module):
    """A parameter plus a buffer with deterministic values."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        values = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8
        self.weight = nn.Parameter(values.to(dtype))
        self.register_buffer("scale", torch.tensor([0.5, 0.25], dtype=torch.float32))


class _NamedParamsModule(nn.Module):
    """Parameters registered in the given order, each filled with its index."""

    def __init__(self, names: list[str], offset: float = 0.0) -> None:
        super().__init__()
        for index, name in enumerate(names):
            setattr(self, name, nn.Parameter(torch.full((2,), float(index) + offset)))


class _TiedModule(nn.Module):
    """Two linears with identical values; optionally tied plus an aliasing buffer."""

    def __init__(self, *, tied: bool) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4, bias=False)
        self.b = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.a.weight.copy_(torch.arange(16, dtype=torch.float32).reshape(4, 4))
            self.b.weight.copy_(self.a.weight)
        if tied:
            self.b.weight = self.a.weight
            self.register_buffer("view_of_a", self.a.weight.detach()[0])
        else:
            self.register_buffer("view_of_a", self.a.weight.detach()[0].clone())


def _flip_bit(tensor: torch.Tensor, byte_index: int, bit: int) -> None:
    """Flip one bit of a contiguous tensor in place through its uint8 view."""
    raw = tensor.detach().reshape(-1).view(torch.uint8)
    raw[byte_index] = int(raw[byte_index]) ^ (1 << bit)


def _fqns(manifest, kind: str | None = None) -> list[str]:
    return [entry.fqn for entry in manifest.entries if kind is None or entry.kind == kind]


def _digest_of(manifest, fqn: str) -> str:
    return next(entry.sha256 for entry in manifest.entries if entry.fqn == fqn)


def _assert_close_passes(left: torch.Tensor, right: torch.Tensor) -> None:
    torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)


# --------------------------------------------------------------------------- #
# Canonical bytes and digests
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_canonical_tensor_bytes_matches_design_formula():
    tensor = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).t()
    assert not tensor.is_contiguous()

    raw = canonical_tensor_bytes(tensor)

    assert raw.dtype == torch.uint8
    assert raw.dim() == 1
    assert raw.numel() == tensor.numel() * tensor.element_size()
    expected = tensor.detach().reshape(-1).contiguous().cpu().view(torch.uint8)
    assert torch.equal(raw, expected)

    scalar = torch.tensor(1.5, dtype=torch.float32)
    assert canonical_tensor_bytes(scalar).numel() == 4
    assert canonical_tensor_bytes(torch.empty(0, dtype=torch.bfloat16)).numel() == 0


@pytest.mark.cpu_only
def test_canonical_json_digest_matches_source_identity_hash():
    sample = {"b": [1, 2, {"z": torch.bfloat16}], "a": ("x", None, 3.5)}
    assert weight_manifest_mod._canonical_json_digest(sample) == _canonical_hash(sample)


@pytest.mark.cpu_only
def test_entries_sorted_by_fqn_regardless_of_registration_order():
    manifest = build_weight_manifest(_NamedParamsModule(["zeta", "alpha", "mid"]))
    assert _fqns(manifest) == ["alpha", "mid", "zeta"]
    assert all(entry.kind == "param" for entry in manifest.entries)


@pytest.mark.cpu_only
def test_manifest_is_deterministic_and_context_does_not_affect_digest():
    module = _TwoTensorModule()
    first = build_weight_manifest(module, context={"boundary": "first"})
    second = build_weight_manifest(module, context={"boundary": "second", "extra": 1})

    assert first.manifest_format_version == WEIGHT_MANIFEST_FORMAT_VERSION
    assert first.manifest_sha256 == second.manifest_sha256
    assert first.entries == second.entries
    assert first.skipped == second.skipped
    assert first.alias_groups == second.alias_groups
    assert first.manifest_sha256 == weight_manifest_mod._canonical_json_digest(
        [entry.to_dict() for entry in first.entries]
    )
    assert first.context["boundary"] == "first"
    assert second.context["extra"] == 1
    for key in ("torch_version", "hostname", "pid", "created_at", "build_seconds", "bytes_hashed"):
        assert key in first.context
    assert first.context["entry_count"] == 2
    assert first.context["skipped_count"] == 0
    # 8 bf16 elements + 2 fp32 elements.
    assert first.context["bytes_hashed"] == 8 * 2 + 2 * 4


@pytest.mark.cpu_only
def test_entry_metadata_records_layout_and_kinds():
    manifest = build_weight_manifest(_TwoTensorModule())
    by_fqn = manifest.entries_by_fqn()
    weight = by_fqn["weight"]
    scale = by_fqn["scale"]

    assert weight.kind == "param"
    assert weight.dtype == "torch.bfloat16"
    assert weight.shape == (2, 4)
    assert weight.stride == (4, 1)
    assert weight.storage_offset == 0
    assert weight.nbytes == 16
    assert scale.kind == "buffer"
    assert scale.dtype == "torch.float32"
    assert scale.nbytes == 8
    assert manifest.entries_by_fqn(("buffer",)).keys() == {"scale"}


# --------------------------------------------------------------------------- #
# Corruption injection: the contract the E2E harness relies on
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_single_bit_flip_fails_manifest_and_names_only_that_fqn():
    module = _TwoTensorModule()
    reference = module.weight.detach().clone()
    before = build_weight_manifest(module)

    # Element 3 (0.375) lives in bytes 6-7; bit 0 of byte 6 is its lowest mantissa bit.
    _flip_bit(module.weight, byte_index=6, bit=0)
    after = build_weight_manifest(module)

    with pytest.raises(AssertionError):
        _assert_close_passes(module.weight.detach(), reference)

    diff = compare_weight_manifests(before, after)
    assert not diff.is_empty
    assert diff.digest_diffs == ("weight",)
    assert diff.metadata_diffs == ()
    assert diff.missing_in_actual == () and diff.unexpected_in_actual == ()
    assert diff.exempted_digest_diffs == ()
    assert _digest_of(before, "scale") == _digest_of(after, "scale")


@pytest.mark.cpu_only
def test_signed_zero_flip_fails_manifest_but_passes_assert_close():
    module = _TwoTensorModule()
    assert module.weight[0, 0].item() == 0.0
    reference = module.weight.detach().clone()
    before = build_weight_manifest(module)

    # Byte 1 is the high byte of element 0; bit 7 is the sign bit: +0.0 -> -0.0.
    _flip_bit(module.weight, byte_index=1, bit=7)
    assert module.weight[0, 0].item() == 0.0
    assert torch.signbit(module.weight[0, 0]).item()
    after = build_weight_manifest(module)

    _assert_close_passes(module.weight.detach(), reference)
    diff = compare_weight_manifests(before, after)
    assert diff.digest_diffs == ("weight",)
    assert not diff.is_empty


@pytest.mark.cpu_only
def test_nan_payload_change_fails_manifest_but_passes_assert_close():
    module = _TwoTensorModule()
    with torch.no_grad():
        module.weight[0, 0] = float("nan")
    reference = module.weight.detach().clone()
    before = build_weight_manifest(module)

    # Flip the lowest mantissa bit of element 0: still NaN, different payload.
    _flip_bit(module.weight, byte_index=0, bit=0)
    assert torch.isnan(module.weight[0, 0]).item()
    after = build_weight_manifest(module)

    _assert_close_passes(module.weight.detach(), reference)
    diff = compare_weight_manifests(before, after)
    assert diff.digest_diffs == ("weight",)
    assert not diff.is_empty


# --------------------------------------------------------------------------- #
# Layout, aliases, skipped tensors
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_non_contiguous_tensor_hashes_logical_bytes_and_records_stride():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    class _Holder(nn.Module):
        def __init__(self, tensor: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(tensor)

    strided = _Holder(base.t())
    assert not strided.weight.is_contiguous()
    dense = _Holder(base.t().contiguous())

    strided_manifest = build_weight_manifest(strided)
    dense_manifest = build_weight_manifest(dense)

    assert _digest_of(strided_manifest, "weight") == _digest_of(dense_manifest, "weight")
    assert strided_manifest.entries_by_fqn()["weight"].stride == (1, 4)
    assert dense_manifest.entries_by_fqn()["weight"].stride == (3, 1)

    diff = compare_weight_manifests(strided_manifest, dense_manifest)
    assert diff.digest_diffs == ()
    assert diff.metadata_diffs == (("weight", "stride", (1, 4), (3, 1)),)
    assert not diff.is_empty


@pytest.mark.cpu_only
def test_alias_groups_partition_tied_and_view_tensors():
    tied = build_weight_manifest(_TiedModule(tied=True))
    untied = build_weight_manifest(_TiedModule(tied=False))

    assert _fqns(tied) == ["a.weight", "b.weight", "view_of_a"]
    assert tied.alias_groups == (("a.weight", "b.weight", "view_of_a"),)
    assert untied.alias_groups == ()
    # Same bytes everywhere: only the alias structure differs.
    assert tied.manifest_sha256 == untied.manifest_sha256

    diff = compare_weight_manifests(tied, untied)
    assert diff.digest_diffs == () and diff.metadata_diffs == ()
    assert diff.alias_groups_only_in_expected == (("a.weight", "b.weight", "view_of_a"),)
    assert diff.alias_groups_only_in_actual == ()
    assert not diff.is_empty


@pytest.mark.cpu_only
def test_empty_storage_tensors_do_not_form_alias_groups():
    module = _NamedParamsModule([])
    module.first = nn.Parameter(torch.empty(0))
    module.second = nn.Parameter(torch.empty(0))

    manifest = build_weight_manifest(module)

    assert manifest.alias_groups == ()
    assert [entry.nbytes for entry in manifest.entries] == [0, 0]
    assert all(entry.sha256 == hashlib.sha256(b"").hexdigest() for entry in manifest.entries)


@pytest.mark.cpu_only
def test_meta_tensors_are_skipped_with_reason():
    class _PartlyMeta(nn.Module):
        def __init__(self, materialized: bool) -> None:
            super().__init__()
            device = "cpu" if materialized else "meta"
            self.weight = nn.Parameter(torch.zeros(2, 2, device=device))
            self.register_buffer("scale", torch.ones(2))

    meta_manifest = build_weight_manifest(_PartlyMeta(materialized=False))
    real_manifest = build_weight_manifest(_PartlyMeta(materialized=True))

    assert _fqns(meta_manifest) == ["scale"]
    assert meta_manifest.skipped == (
        SkippedTensor("weight", "param", "meta_device", "torch.float32", (2, 2)),
    )
    assert meta_manifest.context["skipped_count"] == 1

    diff = compare_weight_manifests(meta_manifest, real_manifest)
    assert diff.unexpected_in_actual == ("weight",)
    assert diff.skipped_only_in_expected == (
        SkippedTensor("weight", "param", "meta_device", "torch.float32", (2, 2)),
    )
    assert diff.skipped_only_in_actual == ()
    assert diff.skipped_diffs == ()
    assert not diff.is_empty
    assert "weight (param meta_device torch.float32 [2, 2])" in diff.describe("meta", "real")


class _MetaHolder(nn.Module):
    """A meta-device `weight` (skipped by the manifest) next to a real `scale` buffer."""

    def __init__(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        shape: tuple[int, ...] = (2, 2),
        as_buffer: bool = False,
    ) -> None:
        super().__init__()
        tensor = torch.zeros(*shape, dtype=dtype, device="meta")
        if as_buffer:
            self.register_buffer("weight", tensor)
        else:
            self.weight = nn.Parameter(tensor)
        self.register_buffer("scale", torch.ones(2))


@pytest.mark.cpu_only
@pytest.mark.parametrize("variant", ["dtype", "shape", "kind"])
def test_skipped_records_with_same_reason_but_different_metadata_differ(variant: str):
    expected = build_weight_manifest(_MetaHolder())
    if variant == "dtype":
        actual = build_weight_manifest(_MetaHolder(dtype=torch.bfloat16))
    elif variant == "shape":
        actual = build_weight_manifest(_MetaHolder(shape=(4,)))
    else:
        actual = build_weight_manifest(_MetaHolder(as_buffer=True))

    # Only `scale` is hashed, so the whole-manifest digests agree; the fast path
    # must not hide a skipped record that changed kind, dtype, or shape.
    assert expected.manifest_sha256 == actual.manifest_sha256
    diff = compare_weight_manifests(expected, actual)

    assert not diff.is_empty
    assert diff.skipped_only_in_expected == () and diff.skipped_only_in_actual == ()
    assert [(left.fqn, right.fqn) for left, right in diff.skipped_diffs] == [("weight", "weight")]
    left, right = diff.skipped_diffs[0]
    assert left.reason == right.reason == "meta_device"
    assert getattr(left, variant) != getattr(right, variant)
    report = diff.describe("donor", "receiver")
    assert "skipped records differ" in report
    assert "weight expected=(param meta_device torch.float32 [2, 2]) actual=(" in report


# --------------------------------------------------------------------------- #
# Comparison semantics
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_format_version_differences_never_compare():
    manifest = build_weight_manifest(_TwoTensorModule())
    other = dataclasses.replace(
        manifest, manifest_format_version=WEIGHT_MANIFEST_FORMAT_VERSION + 1
    )
    with pytest.raises(ValueError, match="format versions"):
        compare_weight_manifests(manifest, other)


@pytest.mark.cpu_only
def test_identical_manifests_compare_empty_and_describe_says_so():
    module = _TwoTensorModule()
    diff = compare_weight_manifests(build_weight_manifest(module), build_weight_manifest(module))
    assert diff.is_empty
    assert "identical" in diff.describe("baseline rank0", "receiver rank0")


@pytest.mark.cpu_only
def test_compare_exemptions_apply_only_to_digests():
    expected = build_weight_manifest(_TwoTensorModule())
    shifted_module = _TwoTensorModule()
    with torch.no_grad():
        shifted_module.weight.add_(1)
    shifted = build_weight_manifest(shifted_module)

    strict = compare_weight_manifests(expected, shifted)
    assert strict.digest_diffs == ("weight",)
    assert not strict.is_empty

    exempted = compare_weight_manifests(expected, shifted, exempt_patterns=("wei*",))
    assert exempted.is_empty
    assert exempted.digest_diffs == ()
    assert exempted.exempted_digest_diffs == ("weight",)

    class _Reshaped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 2, dtype=torch.bfloat16))
            self.register_buffer("scale", torch.tensor([0.5, 0.25], dtype=torch.float32))

    reshaped = compare_weight_manifests(
        expected, build_weight_manifest(_Reshaped()), exempt_patterns=("weight",)
    )
    assert ("weight", "shape", (2, 4), (4, 2)) in reshaped.metadata_diffs
    assert reshaped.exempted_digest_diffs == ("weight",)
    assert not reshaped.is_empty


@pytest.mark.cpu_only
def test_compare_kinds_filter_ignores_other_kind():
    expected = build_weight_manifest(_TwoTensorModule())
    module = _TwoTensorModule()
    with torch.no_grad():
        module.scale.mul_(2)
    actual = build_weight_manifest(module)

    assert compare_weight_manifests(expected, actual).digest_diffs == ("scale",)
    assert compare_weight_manifests(expected, actual, kinds=("param",)).is_empty
    with pytest.raises(ValueError, match="Unknown tensor kind"):
        compare_weight_manifests(expected, actual, kinds=("weights",))


@pytest.mark.cpu_only
def test_describe_lists_first_differences_and_avoids_failure_markers():
    names = [f"p{index}" for index in range(5)]
    expected = build_weight_manifest(
        _NamedParamsModule(names), context={"role": "baseline", "family": "final", "rank": 0}
    )
    actual = build_weight_manifest(
        _NamedParamsModule(names, offset=1.0),
        context={"role": "receiver", "family": "final", "rank": 0, "boundary": "end"},
    )
    diff = compare_weight_manifests(expected, actual)
    assert diff.digest_diffs == tuple(names)

    report = diff.describe("baseline rank0", "receiver rank0", limit=2)

    assert "Weight manifests differ: baseline rank0 vs receiver rank0" in report
    assert "role='baseline'" in report and "role='receiver'" in report
    assert "boundary='end'" in report
    assert "digest=5" in report
    # Entry lines render " expected=<digest>"; the counts line uses "-expected=".
    assert report.count(" expected=") == 2
    assert "... and 3 more" in report
    assert "torch.float32 [2]" in report
    lowered = report.lower()
    assert not any(marker in lowered for marker in _FAILURE_MARKERS)


# --------------------------------------------------------------------------- #
# Chunk checksums: where two tensors' bytes differ
# --------------------------------------------------------------------------- #

_MASK64 = (1 << 64) - 1


def _reference_weight(offset: int) -> int:
    """The documented checksum weight of a byte offset, in Python integers."""
    state = ((offset + 1) * 0x9E3779B97F4A7C15) & _MASK64
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & _MASK64
    state ^= state >> 31
    return (state >> 33) | 1


def _reference_chunk_checksums(tensor: torch.Tensor, chunk_bytes: int) -> tuple[str, ...]:
    """The documented checksum formula, evaluated in plain Python."""
    raw = canonical_tensor_bytes(tensor).tolist()
    weights = [_reference_weight(offset) for offset in range(min(chunk_bytes, len(raw)))]
    return tuple(
        f"{sum(byte * weights[offset] for offset, byte in enumerate(raw[start : start + chunk_bytes])):016x}"
        for start in range(0, len(raw), chunk_bytes)
    )


class _UInt8BufferModule(nn.Module):
    """A single `uint8` buffer with the given bytes."""

    def __init__(self, values: list[int]) -> None:
        super().__init__()
        self.register_buffer("data", torch.tensor(values, dtype=torch.uint8))


class _KiBWeightModule(nn.Module):
    """A float32 parameter of `numel` elements plus a one-element buffer."""

    def __init__(self, numel: int = 1024) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(numel, dtype=torch.float32) / numel)
        self.register_buffer("scale", torch.tensor([0.5], dtype=torch.float32))


def _byte_of(tensor: torch.Tensor, byte_index: int) -> int:
    return int(tensor.detach().reshape(-1).view(torch.uint8)[byte_index])


@pytest.mark.cpu_only
def test_checksum_weights_follow_the_documented_formula() -> None:
    weights = weight_manifest_mod._checksum_weights(1 << 20)

    assert weights.dtype == torch.int64 and weights.numel() == 1 << 20
    assert int(weights.min()) >= 1 and int(weights.max()) < 1 << 31
    for offset in (0, 1, 2, 3, 12345, (1 << 20) - 1):
        assert int(weights[offset]) == _reference_weight(offset)
    # Pinned, so a change to the formula cannot go unnoticed.
    assert weight_manifest_mod.chunk_checksums(torch.arange(4, dtype=torch.uint8), 4) == (
        "00000001b2d2414e",
    )


@pytest.mark.cpu_only
def test_chunk_checksums_follow_the_documented_formula() -> None:
    # Non-contiguous: the checksums cover the logical bytes, like the digest.
    tensor = torch.arange(1000, dtype=torch.int16).reshape(10, 100)[:, ::2]
    checksums = weight_manifest_mod.chunk_checksums(tensor, 256)

    assert checksums == _reference_chunk_checksums(tensor, 256)
    assert len(checksums) == 4  # 1000 bytes: three full chunks and a 232-byte tail
    assert weight_manifest_mod.chunk_checksums(torch.empty(0), 256) == ()


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunk_bytes", [0, (1 << 24) + 1])
def test_chunk_checksums_reject_chunk_sizes_without_exact_sums(chunk_bytes: int) -> None:
    with pytest.raises(ValueError, match="chunk_bytes"):
        weight_manifest_mod.chunk_checksums(torch.ones(4), chunk_bytes)


@pytest.mark.cpu_only
def test_chunk_checksums_tell_apart_buffers_with_equal_position_weighted_sums() -> None:
    # Weighting bytes by position alone would give both buffers 2 * 1 + 0 * 2 == 0 * 1 + 1 * 2.
    first = _UInt8BufferModule([2, 0])
    second = _UInt8BufferModule([0, 1])

    assert weight_manifest_mod.chunk_checksums(first.data) != (
        weight_manifest_mod.chunk_checksums(second.data)
    )
    diff = compare_weight_manifests(build_weight_manifest(first), build_weight_manifest(second))
    assert diff.digest_diffs == ("data",)
    assert "1 of 1 1 MiB chunks differ (bytes 0-2)" in diff.describe("baseline", "donor")


@pytest.mark.cpu_only
def test_manifest_records_chunk_checksums_device_and_scheme() -> None:
    manifest = build_weight_manifest(_KiBWeightModule(), chunk_bytes=1024)
    entries = manifest.entries_by_fqn()

    assert entries["weight"].chunk_bytes == 1024
    assert len(entries["weight"].chunk_checksums) == 4
    assert len(entries["scale"].chunk_checksums) == 1
    assert {entry.chunk_device for entry in manifest.entries} == {"cpu"}
    assert manifest.context["chunk_checksum_scheme"] == weight_manifest_mod.CHUNK_CHECKSUM_SCHEME
    assert manifest.manifest_format_version == WEIGHT_MANIFEST_FORMAT_VERSION


@pytest.mark.cpu_only
def test_describe_names_a_single_changed_byte_and_its_delta() -> None:
    module = _KiBWeightModule()
    before = build_weight_manifest(module, chunk_bytes=1024)
    original = _byte_of(module.weight, 2053)
    _flip_bit(module.weight, byte_index=2053, bit=3)
    after = build_weight_manifest(module, chunk_bytes=1024)

    report = compare_weight_manifests(before, after).describe("baseline", "donor")

    delta = (original ^ 8) - original
    assert (
        "1 of 4 1 KiB chunks differ (bytes 2048-3072); "
        f"consistent with a single change of {delta:+d} at byte 2053"
    ) in report
    lowered = report.lower()
    assert not any(marker in lowered for marker in _FAILURE_MARKERS)


@pytest.mark.cpu_only
def test_describe_does_not_claim_a_change_that_several_bytes_can_mimic() -> None:
    # Raising bytes 45252 and 45253 by one and lowering byte 64564 by one moves the
    # checksum exactly as raising byte 64565 by one would, so the unchanged byte
    # 64565 is the only single-byte match.
    weight = _reference_weight
    assert weight(45252) + weight(45253) - weight(64564) == weight(64565)
    values = [100] * 65536
    before = build_weight_manifest(_UInt8BufferModule(values))
    values[45252] += 1
    values[45253] += 1
    values[64564] -= 1
    after = build_weight_manifest(_UInt8BufferModule(values))

    report = compare_weight_manifests(before, after).describe("baseline", "donor")

    assert (
        "1 of 1 1 MiB chunks differ (bytes 0-65536); "
        "consistent with a single change of +1 at byte 64565"
    ) in report
    assert "byte 64565 changed" not in report


@pytest.mark.cpu_only
def test_describe_merges_adjacent_chunks_and_ends_at_the_tensor_size() -> None:
    # 1000 float32 elements: 4000 bytes, so the last 1 KiB chunk holds 928 bytes.
    module = _KiBWeightModule(numel=1000)
    before = build_weight_manifest(module, chunk_bytes=1024)
    for byte_index in (100, 2100, 2101, 3990):
        _flip_bit(module.weight, byte_index=byte_index, bit=0)
    after = build_weight_manifest(module, chunk_bytes=1024)

    report = compare_weight_manifests(before, after).describe("baseline", "donor")

    assert "3 of 4 1 KiB chunks differ (bytes 0-1024, bytes 2048-4000)" in report
    assert report.count("consistent with a single change of") == 2
    assert "at byte 100;" in report and "at byte 3990" in report
    assert "more than one byte changed in bytes 2048-3072" in report


@pytest.mark.cpu_only
def test_describe_leaves_size_differences_to_the_metadata_report() -> None:
    # Zero bytes add nothing to a checksum, so the padded buffer keeps the same chunk checksums.
    expected = build_weight_manifest(_UInt8BufferModule([1, 2, 3, 4]), chunk_bytes=8)
    actual = build_weight_manifest(_UInt8BufferModule([1, 2, 3, 4, 0]), chunk_bytes=8)

    report = compare_weight_manifests(expected, actual).describe("baseline", "donor")

    assert "data nbytes: expected=4 actual=5" in report
    digest_line = next(line for line in report.splitlines() if line.startswith("  data torch."))
    assert "chunk" not in digest_line


@pytest.mark.cpu_only
def test_describe_cannot_locate_differences_that_every_cpu_chunk_agrees_on() -> None:
    expected = build_weight_manifest(_KiBWeightModule(), chunk_bytes=1024)
    weight = dataclasses.replace(expected.entries_by_fqn()["weight"], sha256="0" * 64)
    actual = dataclasses.replace(
        expected,
        entries=tuple(weight if entry.fqn == "weight" else entry for entry in expected.entries),
    )

    report = compare_weight_manifests(expected, actual).describe("baseline", "donor")

    assert "every chunk checksum agrees, so the checksums cannot locate the difference" in report


@pytest.mark.cpu_only
def test_describe_skips_chunk_notes_when_the_checksum_schemes_differ() -> None:
    module = _KiBWeightModule()
    expected = build_weight_manifest(module, chunk_bytes=1024)
    _flip_bit(module.weight, byte_index=10, bit=0)
    actual = build_weight_manifest(module, chunk_bytes=1024)
    actual = dataclasses.replace(
        actual, context={**actual.context, "chunk_checksum_scheme": "an-older-scheme"}
    )

    report = compare_weight_manifests(expected, actual).describe("baseline", "donor")

    assert "chunk checksums do not compare" in report
    assert "chunks differ" not in report


@pytest.mark.cpu_only
def test_building_fails_when_a_tensor_changes_while_it_is_hashed(monkeypatch) -> None:
    original = weight_manifest_mod.canonical_tensor_bytes

    def hash_then_write(tensor: torch.Tensor) -> torch.Tensor:
        raw = original(tensor)
        if raw.numel() > 100:
            tensor.detach().reshape(-1).view(torch.uint8)[100] ^= 1
        return raw

    monkeypatch.setattr(weight_manifest_mod, "canonical_tensor_bytes", hash_then_write)

    with pytest.raises(RuntimeError, match="bytes of weight changed while its entry was built"):
        build_weight_manifest(_KiBWeightModule(), chunk_bytes=1024)


@pytest.mark.cpu_only
def test_version_1_manifests_still_load_and_compare_with_version_2(tmp_path: Path) -> None:
    current = build_weight_manifest(_TwoTensorModule())
    entries = [
        {key: value for key, value in entry.to_dict().items() if not key.startswith("chunk_")}
        for entry in current.entries
    ]
    payload = {
        "manifest_format_version": 1,
        "entries": entries,
        "skipped": [],
        "alias_groups": [],
        "manifest_sha256": weight_manifest_mod._canonical_json_digest(entries),
        "context": {"role": "baseline"},
    }
    path = tmp_path / manifest_file_name("final", "baseline", 0)
    path.write_text(json.dumps(payload), encoding="utf-8")

    legacy = load_weight_manifest(path)

    assert legacy.manifest_format_version == 1
    assert [entry.chunk_checksums for entry in legacy.entries] == [(), ()]
    assert compare_weight_manifests(legacy, current).is_empty


@pytest.mark.cpu_only
@pytest.mark.parametrize("chunks_per_reduction", [1, 16])
def test_chunk_checksums_do_not_depend_on_the_reduction_size(
    monkeypatch: pytest.MonkeyPatch, chunks_per_reduction: int
) -> None:
    # A reduction of `chunks_per_reduction` 1 KiB chunks holds 8 bytes of int64 per byte.
    monkeypatch.setattr(
        weight_manifest_mod, "_CHECKSUM_REDUCTION_BYTES", chunks_per_reduction * 8 * 1024
    )
    generator = torch.Generator().manual_seed(0)
    # 41,500 bytes: 40 full chunks over several reductions, and a tail.
    tensor = torch.randint(0, 256, (41_500,), dtype=torch.uint8, generator=generator)

    assert weight_manifest_mod.chunk_checksums(tensor, 1024) == _reference_chunk_checksums(
        tensor, 1024
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_chunk_checksums_are_equal_on_cuda_and_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # 41,500 bytes with 1 KiB chunks and 16 chunks per reduction: three reductions and a tail.
    monkeypatch.setattr(weight_manifest_mod, "_CHECKSUM_REDUCTION_BYTES", 16 * 8 * 1024)
    generator = torch.Generator().manual_seed(0)
    tensor = torch.randint(0, 256, (41_500,), dtype=torch.uint8, generator=generator)
    expected = _reference_chunk_checksums(tensor, 1024)

    assert weight_manifest_mod.chunk_checksums(tensor, 1024) == expected
    assert weight_manifest_mod.chunk_checksums(tensor.cuda(), 1024) == expected
    module = _KiBWeightModule().cuda()
    cuda_entries = build_weight_manifest(module).entries
    module.cpu()
    cpu_entries = build_weight_manifest(module).entries
    assert {entry.chunk_device for entry in cuda_entries} == {"cuda"}
    assert [dataclasses.replace(entry, chunk_device="") for entry in cuda_entries] == [
        dataclasses.replace(entry, chunk_device="") for entry in cpu_entries
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_describe_blames_the_hashed_host_copy_when_every_cuda_chunk_agrees(monkeypatch) -> None:
    module = _KiBWeightModule().cuda()
    expected = build_weight_manifest(module, chunk_bytes=1024)
    original = weight_manifest_mod.canonical_tensor_bytes

    def corrupted_host_copy(tensor: torch.Tensor) -> torch.Tensor:
        raw = original(tensor)
        if raw.numel() > 100:
            raw = raw.clone()
            raw[100] ^= 1
        return raw

    monkeypatch.setattr(weight_manifest_mod, "canonical_tensor_bytes", corrupted_host_copy)
    actual = build_weight_manifest(module, chunk_bytes=1024)

    report = compare_weight_manifests(expected, actual).describe("baseline", "donor")

    assert compare_weight_manifests(expected, actual).digest_diffs == ("weight",)
    assert (
        "every device chunk checksum agrees, so the device bytes most likely match "
        "and the hashed host copies differ"
    ) in report


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_describe_locates_a_changed_byte_under_a_cuda_default_device() -> None:
    diff = compare_weight_manifests(
        build_weight_manifest(_UInt8BufferModule([1, 2, 3, 4])),
        build_weight_manifest(_UInt8BufferModule([1, 2, 7, 4])),
    )

    with torch.device("cuda"):
        report = diff.describe("baseline", "donor")

    assert (
        "1 of 1 1 MiB chunks differ (bytes 0-4); consistent with a single change of +4 at byte 2"
    ) in report


# --------------------------------------------------------------------------- #
# Serialization and file naming
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_manifest_file_name_validates_parts():
    assert manifest_file_name("final", "baseline", 0) == "manifest.final.baseline.rank0.json"
    assert manifest_file_name("transfer", "receiver", 7) == "manifest.transfer.receiver.rank7.json"
    with pytest.raises(ValueError, match="family"):
        manifest_file_name("interim", "baseline", 0)
    with pytest.raises(ValueError, match="role"):
        manifest_file_name("final", "bad role", 0)
    with pytest.raises(ValueError, match="role"):
        manifest_file_name("final", "", 0)
    with pytest.raises(ValueError, match="rank"):
        manifest_file_name("final", "baseline", -1)
    with pytest.raises(ValueError, match="rank"):
        manifest_file_name("final", "baseline", True)


@pytest.mark.cpu_only
def test_write_load_roundtrip_is_atomic_and_refuses_overwrite(tmp_path: Path):
    manifest = build_weight_manifest(_TiedModule(tied=True), context={"boundary": "unit"})
    path = tmp_path / manifest_file_name("final", "baseline", 0)

    write_weight_manifest(manifest, path)

    assert load_weight_manifest(path) == manifest
    assert not list(tmp_path.glob("*.tmp"))
    match = WEIGHT_MANIFEST_FILE_PATTERN.match(path.name)
    assert match is not None
    assert match.group("family") == "final"
    assert match.group("role") == "baseline"
    assert match.group("rank") == "0"

    text = path.read_text(encoding="utf-8")
    assert text == serialize_weight_manifest(manifest)
    assert text.endswith("\n")
    payload = json.loads(text)
    assert list(payload) == sorted(payload)
    assert payload["alias_groups"] == [["a.weight", "b.weight", "view_of_a"]]

    with pytest.raises(FileExistsError):
        write_weight_manifest(manifest, path)


@pytest.mark.cpu_only
def test_failed_write_leaves_no_tmp_file(monkeypatch, tmp_path: Path):
    """A write that fails mid-way must remove its .tmp: nothing cleans it up
    later, and it reads as a manifest mid-write to any directory scan."""
    manifest = build_weight_manifest(_TiedModule(tied=True), context={"boundary": "unit"})
    path = tmp_path / manifest_file_name("final", "baseline", 0)

    # Fail at the rename, after the .tmp has been written: this is the point
    # where a leftover would otherwise survive.
    def _boom(_src, _dst):
        raise OSError("rename failure")

    monkeypatch.setattr(weight_manifest_mod.os, "replace", _boom)
    with pytest.raises(OSError, match="rename failure"):
        write_weight_manifest(manifest, path)

    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------- #
# Env-gated writer
# --------------------------------------------------------------------------- #


@pytest.mark.cpu_only
def test_maybe_write_is_noop_without_dir(monkeypatch, tmp_path: Path):
    monkeypatch.delenv(WEIGHT_MANIFEST_DIR_ENV, raising=False)
    monkeypatch.setenv(WEIGHT_MANIFEST_ROLE_ENV, "baseline")

    assert maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=0) is None
    monkeypatch.setenv(WEIGHT_MANIFEST_DIR_ENV, "")
    assert maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=0) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.cpu_only
def test_maybe_write_requires_valid_role(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(WEIGHT_MANIFEST_DIR_ENV, str(tmp_path))
    monkeypatch.delenv(WEIGHT_MANIFEST_ROLE_ENV, raising=False)
    with pytest.raises(ValueError, match="role"):
        maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=0)

    monkeypatch.setenv(WEIGHT_MANIFEST_ROLE_ENV, "bad role")
    with pytest.raises(ValueError, match="role"):
        maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=0)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.cpu_only
def test_maybe_write_rejects_bad_family_or_rank(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(WEIGHT_MANIFEST_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(WEIGHT_MANIFEST_ROLE_ENV, "donor")
    with pytest.raises(ValueError, match="family"):
        maybe_write_weight_manifest(_TwoTensorModule(), family="interim", rank=0)
    with pytest.raises(ValueError, match="rank"):
        maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=-1)
    with pytest.raises(ValueError, match="rank"):
        maybe_write_weight_manifest(_TwoTensorModule(), family="final", rank=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.cpu_only
def test_maybe_write_writes_expected_path_and_context(monkeypatch, tmp_path: Path):
    target_dir = tmp_path / "manifests"
    monkeypatch.setenv(WEIGHT_MANIFEST_DIR_ENV, str(target_dir))
    monkeypatch.setenv(WEIGHT_MANIFEST_ROLE_ENV, "receiver")
    messages: list[str] = []

    class _Logger:
        def info(self, message: str) -> None:
            messages.append(message)

    monkeypatch.setattr(weight_manifest_mod, "logger", _Logger())

    result = maybe_write_weight_manifest(
        _TwoTensorModule(),
        family="transfer",
        rank=1,
        context={"boundary": "receiver_p2p_success", "checkpoint_format": "MX"},
    )

    assert result is not None
    assert result.path == target_dir / "manifest.transfer.receiver.rank1.json"
    assert result.entry_count == 2
    assert result.skipped_count == 0
    assert result.bytes_hashed == 8 * 2 + 2 * 4
    assert result.build_seconds >= 0 and result.write_seconds >= 0

    manifest = load_weight_manifest(result.path)
    assert manifest.context["role"] == "receiver"
    assert manifest.context["family"] == "transfer"
    assert manifest.context["rank"] == 1
    assert manifest.context["boundary"] == "receiver_p2p_success"
    assert manifest.context["checkpoint_format"] == "MX"
    assert manifest.context["entry_count"] == 2

    assert len(messages) == 1
    assert "Wrote transfer weight manifest" in messages[0]
    assert not any(marker in messages[0].lower() for marker in _FAILURE_MARKERS)

    with pytest.raises(FileExistsError):
        maybe_write_weight_manifest(_TwoTensorModule(), family="transfer", rank=1)


@pytest.mark.cpu_only
def test_load_rejects_stale_manifest_digest(tmp_path: Path):
    manifest = build_weight_manifest(_TwoTensorModule())
    path = tmp_path / manifest_file_name("final", "baseline", 0)
    write_weight_manifest(manifest, path)

    # Tamper with an entry but keep the stored whole-manifest digest.
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["entries"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest_sha256"):
        load_weight_manifest(path)


@pytest.mark.cpu_only
def test_compare_does_not_trust_stale_manifest_digest():
    manifest = build_weight_manifest(_TwoTensorModule())
    tampered_entries = tuple(
        dataclasses.replace(entry, sha256="0" * 64) if entry.fqn == "weight" else entry
        for entry in manifest.entries
    )
    # Same stored `manifest_sha256`, different entries: the fast path must not apply.
    stale = dataclasses.replace(manifest, entries=tampered_entries)

    diff = compare_weight_manifests(manifest, stale)

    assert diff.digest_diffs == ("weight",)
    assert not diff.is_empty


# --------------------------------------------------------------------------- #
# CUDA synchronization (skipped without a GPU)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_tensors_are_synchronized_before_hashing():
    module = _TwoTensorModule(dtype=torch.float32).cuda()
    expected_weight = (torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8) * 3
    expected_digest = hashlib.sha256(canonical_tensor_bytes(expected_weight).numpy()).hexdigest()

    with torch.no_grad():
        module.weight.mul_(3)  # enqueued asynchronously; the manifest must observe it
    manifest = build_weight_manifest(module)

    assert _digest_of(manifest, "weight") == expected_digest
    assert manifest.entries_by_fqn()["weight"].dtype == "torch.float32"
    assert manifest.context["bytes_hashed"] == 8 * 4 + 2 * 4

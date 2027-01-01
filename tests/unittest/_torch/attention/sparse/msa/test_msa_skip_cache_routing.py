# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that a captured forward cannot invalidate an MSA upload record."""

import ast
from pathlib import Path

import pytest

import tensorrt_llm

pytestmark = pytest.mark.cpu_only

_ROOT = Path(tensorrt_llm.__file__).resolve().parent / "_torch"
# Buffers a captured forward writes on the device.
_DEVICE_WRITTEN = {
    "msa_seq_lens_cuda",
    "msa_cu_kv_lens",
    "msa_out_cache_loc",
    "msa_n_valid_blocks",
    "_msa_prefill_n_valid_blocks",
    "kv_lens_cuda",
}
# Both backends may skip writes only to single-writer buffers.
_SKIPPING = {"copy_msa_metadata": "buffer", "copy": "dst"}


def _receiver_names(node) -> set:
    """Attribute / variable names along the receiver chain of an expression (``self.a[:n].view(...)`` -> {"a"})."""
    names = set()
    while isinstance(node, (ast.Subscript, ast.Attribute, ast.Call)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        node = node.func if isinstance(node, ast.Call) else node.value
    if isinstance(node, ast.Name):
        names.add(node.id)
    return names


def _skipped_device_buffers(tree: ast.AST):
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
        if name not in _SKIPPING:
            continue
        args = {kw.arg: kw.value for kw in node.keywords}
        if name == "copy" and "unchanged" not in args:
            continue
        dst = node.args[1] if len(node.args) > 1 else args.get(_SKIPPING[name])
        if dst is not None:
            bad = _receiver_names(dst) & _DEVICE_WRITTEN
            if bad:
                hits.append((node.lineno, name, sorted(bad)))
    return hits


def test_no_device_written_buffer_goes_through_the_skip_cache() -> None:
    found = []
    for path in sorted(_ROOT.rglob("*.py")):
        src = path.read_text()
        if "copy_msa_metadata" not in src and "unchanged" not in src:
            continue
        for line, helper, bad in _skipped_device_buffers(ast.parse(src)):
            found.append(f"{path.relative_to(_ROOT).as_posix()}:{line} {helper}({', '.join(bad)})")
    assert not found, "device-written buffers routed through the H2D skip cache:\n" + "\n".join(
        found
    )


def test_the_scan_sees_a_skipped_device_buffer() -> None:
    """The scan itself: a skipping helper writing a device-written buffer is reported, a never-skipping one is not."""
    bad = ast.parse(
        "copy_msa_metadata(site=site, buffer=self.msa_seq_lens_cuda, host=host)\n"
        "device_copy.copy(site=site, dst=self.msa_out_cache_loc, src=host, unchanged=True)"
    )
    ok = ast.parse(
        "device_copy.copy(site, self.msa_seq_lens_cuda, host)\ncopy_msa_metadata(site, self.msa_block_table, host)"
    )
    assert [h[1] for h in _skipped_device_buffers(bad)] == ["copy_msa_metadata", "copy"]
    assert _skipped_device_buffers(ok) == []

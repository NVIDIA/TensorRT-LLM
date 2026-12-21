# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vendored PrimTS tree must stay self-contained.

TRT-LLM pins a flashinfer-python release whose own ``flashinfer.attention``
tree is older than the vendored one and whose ``flashinfer_api`` has no trace
templates. A vendored module that imports either would silently bind to the
installed copy, so the compatibility patch rewrites those imports; this test
keeps a future re-vendor from reintroducing them.
"""

import ast
import pathlib
import re

import pytest
import torch

import tensorrt_llm._torch.attention.backends.prims_ts as vendored

_ESCAPING_IMPORT = re.compile(
    r"^\s*(?:from\s+flashinfer\.(?:attention|trace)\b|import\s+flashinfer\.(?:attention|trace)\b)",
    re.MULTILINE,
)


def test_vendored_prims_ts_does_not_import_flashinfer_attention_or_trace() -> None:
    root = pathlib.Path(vendored.__file__).resolve().parent
    offenders = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        source = path.read_text(encoding="utf-8")
        if _ESCAPING_IMPORT.search(source) or any(
            isinstance(node, ast.ImportFrom) and node.level > len(relative.parts)
            for node in ast.walk(ast.parse(source))
        ):
            offenders.append(str(relative))
    offenders.sort()
    assert not offenders, f"vendored modules import the installed flashinfer tree: {offenders}"


@pytest.mark.cpu_only
def test_vendored_prims_ts_pinned_compatibility_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard the metadata ABI of the pinned flashinfer-python, the TRT-LLM group limit and VC QK8."""
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.q_token_kv_block_sparse_metadata import (
        grouping,
        metadata,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.vc_attention import (
        quantization as vc_quant,
    )

    recorded: list[tuple[object, ...]] = []

    def record(*args: object) -> None:
        recorded.append(args)

    bidx, btbl, t2r, qpos = object(), object(), object(), object()
    pidx, pmem, slen, qind = object(), object(), object(), object()
    common = dict(
        q_token_kv_block_sparse_page_indices=pidx,
        q_token_kv_block_sparse_page_memberships=pmem,
        seq_lens=slen,
        metadata_run=record,
        group_size=4,
        sparse_block_size=4,
        storage_page_size=16,
        max_seq_len_kv=128,
        enable_pdl=False,
        locator_head_multiplier=2,
        count_current_block_in_topk=True,
        fixed_query_len=3,
    )

    fixed_plan = metadata.MetadataPlan(qo_indptr=None, packed_query=False, **common)
    fixed_plan.run(bidx, btbl, t2r, qpos)
    assert recorded[-1] == (
        bidx, btbl, t2r, qpos, pidx, pmem, slen, 4, 16, 4, 128, False, 2, True, 3,
    )  # fmt: skip
    assert len(recorded[-1]) == 15

    packed_plan = metadata.MetadataPlan(qo_indptr=qind, packed_query=True, **common)
    packed_plan.run(bidx, btbl, t2r, qpos)
    assert recorded[-1] == (
        bidx, btbl, t2r, qpos, qind, pidx, pmem, slen, 4, 16, 4, 128, False, 2, True, 3,
        None, None, 0,
    )  # fmt: skip
    assert len(recorded[-1]) == 19

    route, counter = object(), object()
    route_plan = metadata.MetadataPlan(
        qo_indptr=qind,
        packed_query=True,
        route_order=route,
        route_order_counter=counter,
        route_order_tail=5,
        **common,
    )
    route_plan.run(bidx, btbl, t2r, qpos)
    assert recorded[-1][-3:] == (route, counter, 5)

    # TRT-LLM enables group_size <= 8 only, at public validation as well as planning.
    assert grouping.validate_group_value(4) == 4
    for wide_group in (16, 32):
        with pytest.raises(ValueError, match="group_size"):
            grouping.validate_group_value(wide_group)

    # VCAttentionPreprocessor.prepare honors explicit qk_dtype=float8_e4m3fn even on SM100.
    calls: list[str] = []
    monkeypatch.setattr(vc_quant, "vc_qk8_dtype", lambda _device: torch.int8)
    monkeypatch.setattr(
        vc_quant, "vc_quantize_fp8", lambda *a, **kw: calls.append("fp8") or object()
    )
    monkeypatch.setattr(
        vc_quant, "vc_quantize_int8", lambda *a, **kw: calls.append("int8") or object()
    )
    x = torch.zeros((1, 16, 1, 4), dtype=torch.bfloat16)
    preprocessor = vc_quant.VCAttentionPreprocessor()
    preprocessor.prepare(x, x, q=x, qk_dtype=torch.float8_e4m3fn)
    preprocessor.prepare(x, x, q=x)
    assert calls == ["fp8", "int8"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU isolation checks for the TriAttention CuTe score kernel entry."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[4]
SOURCE = (
    ROOT
    / "tensorrt_llm/_torch/kv_cache_compression/triattention/triattention_cute_score_fused.py"
)


def _isolated_kernel_entry():
    tree = ast.parse(SOURCE.read_text())
    kernel_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_TriAttentionScoreKernel"
    )
    kernel = next(
        node
        for node in kernel_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "kernel"
    )
    compact_branch = next(
        node
        for node in kernel.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "cutlass.const_expr(self.compact_scores)"
    )
    kernel.decorator_list = []
    kernel.args.defaults = [ast.Constant(None)] * (len(kernel.args.args) - 1)
    kernel.body = kernel.body[: kernel.body.index(compact_branch) + 1]
    kernel.body.append(
        ast.Return(
            ast.Tuple(
                elts=[
                    ast.Name(id=name, ctx=ast.Load())
                    for name in (
                        "tidx",
                        "warp_idx",
                        "lane_idx",
                        "task",
                        "page_shard",
                        "segment",
                        "kv_head",
                        "req_id",
                        "layer_id",
                        "source_length",
                        "page_off",
                        "out_base",
                        "score_start",
                        "output_origin",
                    )
                ],
                ctx=ast.Load(),
            )
        )
    )
    kernel_class.body = [kernel]
    isolated = ast.Module(
        body=[ast.parse("from __future__ import annotations").body[0], kernel_class],
        type_ignores=[],
    )
    ast.fix_missing_locations(isolated)
    arch = SimpleNamespace(
        thread_idx=lambda: (37, 0, 0),
        block_idx=lambda: (17, 0, 0),
        warp_idx=lambda: 1,
        make_warp_uniform=lambda value: value,
    )
    namespace = {
        "cute": SimpleNamespace(arch=arch),
        "cutlass": SimpleNamespace(Int32=int, const_expr=bool),
    }
    exec(compile(isolated, str(SOURCE), "exec"), namespace)
    return namespace["_TriAttentionScoreKernel"]


@pytest.mark.parametrize("compact_scores, expected_origin", [(False, 0), (True, 256)])
def test_kernel_entry_maps_cta_and_compact_score_origin(compact_scores, expected_origin):
    kernel = _isolated_kernel_entry()()
    kernel.page_shards = 3
    kernel.num_kv_heads = 2
    kernel.compact_scores = compact_scores

    # The compact-scores branch reads the module-level CTA_M constant, which the
    # class-only isolated module does not define; rebind it from the real source
    # so the True parametrization executes instead of raising NameError.
    kernel_globals = type(kernel).kernel.__globals__
    if "CTA_M" not in kernel_globals:
        cta_m_value = None
        for node in ast.parse(SOURCE.read_text()).body:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                targets = []
            if any(isinstance(t, ast.Name) and t.id == "CTA_M" for t in targets):
                cta_m_value = node.value
        if cta_m_value is not None:
            try:
                kernel_globals["CTA_M"] = ast.literal_eval(cta_m_value)
            except ValueError:
                assign = ast.Assign(
                    targets=[ast.Name(id="CTA_M", ctx=ast.Store())],
                    value=cta_m_value,
                )
                module = ast.Module(body=[assign], type_ignores=[])
                ast.fix_missing_locations(module)
                exec(compile(module, str(SOURCE), "exec"), kernel_globals)

    result = kernel.kernel(
        seg_page_off=[10, 20, 30],
        seg_req_id=[0, 1, 3],
        seg_layer_id=[4, 5, 6],
        source_lengths=[100, 200, 300, 403],
        seg_out_offset=[1000, 2000, 3000],
        prompt_lengths=[5, 17, 129, 257],
    )

    assert result == (37, 1, 5, 5, 2, 2, 1, 3, 6, 403, 30, 3000, 257, expected_origin)

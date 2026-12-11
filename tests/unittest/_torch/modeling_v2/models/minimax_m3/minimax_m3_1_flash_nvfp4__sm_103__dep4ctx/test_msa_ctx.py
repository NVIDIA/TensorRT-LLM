# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm_103 dep4ctx target's MSA context side (msa_ctx.py, msa_core.py), CPU only.

The modules are loaded from their files under a stand-in package, so the target's __init__ (its native library) does
not run.
"""

import ast
import importlib.util
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu_only

_REPO = pathlib.Path(__file__).resolve().parents[7]
_TARGET = (
    _REPO / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/"
    "minimax_m3_1_flash_nvfp4__sm_103__dep4ctx"
)
_PKG = "_dep4ctx_msa_under_test"


def _load(name: str):
    if _PKG not in sys.modules:
        package = types.ModuleType(_PKG)
        package.__path__ = [str(_TARGET)]
        sys.modules[_PKG] = package
    full = f"{_PKG}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, _TARGET / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def msa_core():
    pytest.importorskip("tensorrt_llm")
    return _load("msa_core")


@pytest.fixture(scope="module")
def msa_ctx():
    pytest.importorskip("tensorrt_llm")
    try:
        return _load("msa_ctx")
    except ImportError as err:  # the family MSA modules need the built bindings
        pytest.skip(f"the family MSA modules are not importable here: {err}")


@pytest.mark.parametrize(
    "default, qhead_per_kv, want",
    [(1700, 16, 512), (300, 16, 304), (512, 16, 512), (100, 1, 128), (3, 16, 8)],
)
def test_prefill2_target_q(msa_ctx, default, qhead_per_kv, want):
    assert msa_ctx.prefill2_target_q(default, qhead_per_kv) == want


def test_lpt_sort_path(msa_ctx):
    shape = dict(q_cap=512, q_bound=16384 * 16, total_rows=2000, head_kv=4)
    assert msa_ctx.lpt_sort_path(20000, has_ext=True, has_triton=True, **shape) == "ext"
    assert msa_ctx.lpt_sort_path(16384, has_ext=False, has_triton=True, **shape) == "triton"
    # Past the Triton program's row cap without the extension: the builder's order stays.
    assert msa_ctx.lpt_sort_path(16385, has_ext=False, has_triton=True, **shape) is None
    assert msa_ctx.lpt_sort_path(100, has_ext=False, has_triton=False, **shape) is None
    # A key that does not fit 61 bits: no sort takes it.
    huge = dict(q_cap=2**20, q_bound=2**40, total_rows=2**20, head_kv=4)
    assert msa_ctx.lpt_sort_path(100, has_ext=True, has_triton=True, **huge) is None


def _family_segment_gather(qo_lens, qo_offsets, page_size, segment_len):
    """msa_indexer._segmented_proxy_plan's gather over an identity page table."""
    seg_pages, seg_shifts = [], []
    row_first_page = num_gathered = 0
    for qo_len, prefix in zip(qo_lens, qo_offsets):
        for first in range(0, qo_len, segment_len):
            n = min(segment_len, qo_len - first)
            pages = (prefix + first + n + page_size - 1) // page_size
            seg_pages.append(pages)
            seg_shifts.append(row_first_page - num_gathered)
            num_gathered += pages
        row_first_page += (prefix + qo_len + page_size - 1) // page_size
    gather = torch.arange(num_gathered)
    gather += torch.repeat_interleave(torch.tensor(seg_shifts), torch.tensor(seg_pages))
    return gather.tolist()


@pytest.mark.parametrize(
    "qo_lens, qo_offsets",
    [([1], [0]), ([300, 129], [5000, 0]), ([16384], [270000]), ([128, 1, 4097], [127, 128, 4096])],
)
def test_segment_page_table_matches_the_family_gather(msa_ctx, qo_lens, qo_offsets):
    table = msa_ctx.segment_page_table(qo_lens, qo_offsets, 128, 128)
    assert table.dtype.name == "int32"
    assert table.tolist() == _family_segment_gather(qo_lens, qo_offsets, 128, 128)


def test_c1_pair(msa_ctx, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    sink = object()
    out = torch.empty((msa_ctx.C1_MIN_ROWS + 5, 2, 128), dtype=torch.bfloat16)
    xq, xsf = msa_ctx.c1_pair(out, sink, combine_takes_o_fp8=True)
    rows, width = out.shape[0], 256
    padded = -(-rows // 128) * 128
    assert xq.shape == (rows, width) and xq.dtype == torch.uint8
    assert xsf.shape == (padded * width // 32,) and xsf.dtype == torch.uint8
    assert int(xsf.count_nonzero()) == 0  # the padded tail's scale bytes stay zero
    assert msa_ctx.c1_pair(out, None, combine_takes_o_fp8=True) is None
    assert msa_ctx.c1_pair(out, sink, combine_takes_o_fp8=False) is None
    short = torch.empty((msa_ctx.C1_MIN_ROWS - 1, 2, 128), dtype=torch.bfloat16)
    assert msa_ctx.c1_pair(short, sink, combine_takes_o_fp8=True) is None
    assert msa_ctx.c1_pair(out.float(), sink, combine_takes_o_fp8=True) is None


def test_proxy_ladder_plan_kwargs(msa_ctx):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_indexer import proxy_plan_kwargs

    assert msa_ctx.MSA_POLICY["prefill_proxy_kv_splits_by_rows"] == msa_ctx.PROXY_LADDER

    def fmha_sm100_plan(*args, maxscore_qo_tile=None, **kwargs):
        return None

    fmha_sm100 = types.SimpleNamespace(fmha_sm100_plan=fmha_sm100_plan)
    qo = torch.tensor([1000], dtype=torch.int32)
    kv = torch.tensor([100000], dtype=torch.int32)
    kwargs = proxy_plan_kwargs(msa_ctx._PROXY_POLICY, fmha_sm100, qo, kv, (0, 1), 128)
    assert kwargs == {"maxscore_qo_tile": 128, "num_kv_splits": 32}
    # Short KV halves the split until each split keeps its minimum pages.
    kv = torch.tensor([2000], dtype=torch.int32)
    kwargs = proxy_plan_kwargs(msa_ctx._PROXY_POLICY, fmha_sm100, qo, kv, (0, 1), 128)
    assert kwargs == {"maxscore_qo_tile": 128, "num_kv_splits": 1}


def _core_source():
    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
            require_msa_module,
        )

        require_msa_module()
        import inspect

        from fmha_sm100.cute.src.sm100.fwd import atten_fwd_nvfp4_kv
    except Exception as err:  # noqa: BLE001 - the packaged MSA kernels are optional here
        pytest.skip(f"the packaged fmha_sm100 core is not importable here: {err}")
    return inspect.getsource(atten_fwd_nvfp4_kv)


def test_generated_core_sources_parse(msa_core):
    src = _core_source()
    epi = msa_core.epilogue_core_source(src)
    ast.parse(epi)
    assert "class SparseAttentionForwardNvfp4KvSm100M31Epi:" in epi
    assert "def _m31_epilogue_xlc32(" in epi and "def _m31_wg_epi(" in epi
    ext = msa_core.exit_core_source(src)
    ast.parse(ext)
    assert "class SparseAttentionForwardNvfp4KvSm100M31:" in ext


def test_generator_refuses_a_moved_source(msa_core):
    with pytest.raises(RuntimeError, match="moved"):
        msa_core.exit_core_source("class Other:\n    pass\n")
    with pytest.raises(RuntimeError, match="moved"):
        msa_core.epilogue_core_source("class Other:\n    pass\n")

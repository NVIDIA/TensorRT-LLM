# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the Kimi K3 Helix16 generation target's adapter to this tree (``g2608``).

The FP4 MLA contract must be this tree's (one source for the layout constants and the global
scales, data-free mode included), the ``fp4_mla_state`` view must read and write this tree's
metadata fields (so this tree's per-step resets reach what the target memoizes), and the inert
shims must behave as documented.
"""

import copy
import dataclasses
import inspect
import os
import re
import subprocess
import sys

import pytest
import torch

from tensorrt_llm._torch.attention_backend import fp4_mla as backend
from tensorrt_llm._torch.attention_backend import trtllm as trtllm_backend
from tensorrt_llm._torch.attention_backend.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import (
    compat,
    runtime,
    step_inputs,
    thop_attention,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import fp4_mla_contract as contract
from tensorrt_llm.mapping import Mapping

# Names the contract defines itself; every other exported name is this tree's object.
_ADAPTED = {
    "Fp4MlaStateView",
    "TARGET_V_LAYOUT",
    "_ensure_workspace_tensor",
    "_fp4_mla_cutedsl_fused_v_transpose_enabled",
    "_fp4_mla_packed_rows_per_seq",
    "bind_fp4_mla_state",
}


def _metadata() -> TrtllmAttentionMetadata:
    """A generation-step attention metadata of this tree, without its constructor's buffers."""
    md = object.__new__(TrtllmAttentionMetadata)
    for f in dataclasses.fields(TrtllmAttentionMetadata):
        if isinstance(getattr(TrtllmAttentionMetadata, f.name, None), property):
            continue  # a property over a private field (set below where needed)
        if f.default is not dataclasses.MISSING:
            object.__setattr__(md, f.name, f.default)
        elif f.default_factory is not dataclasses.MISSING:
            object.__setattr__(md, f.name, f.default_factory())
    md.high_precision_kv_pool = torch.empty(0)
    md._num_contexts = 0
    md._num_tokens = 8
    return md


# ---------------------------------------------------------------------------- FP4 MLA contract


def test_contract_names_are_this_trees_objects():
    for name in contract.__all__:
        if name in _ADAPTED:
            continue
        assert getattr(contract, name) is getattr(backend, name), name


def test_contract_layout_helpers():
    assert contract.TARGET_V_LAYOUT is backend.Fp4MlaVLayout.DUAL_COPY
    assert contract._fp4_mla_cutedsl_fused_v_transpose_enabled() is False
    for num_heads, query_len in ((128, 8), (8, 8), (16, 1), (64, 4)):
        assert contract._fp4_mla_packed_rows_per_seq(
            num_heads, query_len
        ) == backend._fp4_mla_packed_rows_per_seq(
            num_heads, query_len, backend.Fp4MlaVLayout.DUAL_COPY
        )


def test_decode_split_count_fits_the_packed_plan():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.attention import (
        _fp4_mla_decode_ull as decode,
    )

    assert 1 < decode._SPLITS <= contract._FP4_MLA_PACKED_MAX_SPLITS


@pytest.mark.parametrize("data_free", [False, True])
def test_decode_kernel_takes_the_scales_of_this_tree(data_free):
    """The vendored CuTe DSL decode reads this tree's P global scale and headroom check, in both
    scale modes (each mode is fixed at import, so each runs in its own interpreter)."""
    code = (
        "from tensorrt_llm._torch.attention_backend import fp4_mla as b\n"
        "from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_fp4_mla import "
        "fp4_mla_mufu16 as k\n"
        "assert k.FP4_MLA_P_GLOBAL_SCALE == b.FP4_MLA_P_GLOBAL_SCALE, (k.FP4_MLA_P_GLOBAL_SCALE, "
        "b.FP4_MLA_P_GLOBAL_SCALE)\n"
        "assert k.check_fp4_mla_p_anchor_headroom is b.check_fp4_mla_p_anchor_headroom\n"
        "expected = b.FP4_MLA_DATA_FREE_P_GLOBAL_SCALE if b.FP4_MLA_DATA_FREE_SCALES "
        "else 448.0 * 6.0\n"
        "assert b.FP4_MLA_P_GLOBAL_SCALE == expected\n"
        "print(b.fp4_mla_scale_mode_name(), b.FP4_MLA_P_GLOBAL_SCALE)\n"
    )
    env = dict(os.environ)
    env.pop("TRTLLM_FP4_MLA_DATA_FREE_SCALES", None)
    if data_free:
        env["TRTLLM_FP4_MLA_DATA_FREE_SCALES"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-4000:]
    mode = result.stdout.split()[-2]
    assert mode == ("data_free" if data_free else "static")


def test_state_fields_are_this_trees_attributes():
    """Every field the view maps names an attribute this tree's backend reads or writes."""
    sources = inspect.getsource(trtllm_backend) + inspect.getsource(backend)
    for field, (attr, _) in contract._FIELDS.items():
        pattern = rf"(\bself|\bmetadata)\.{re.escape(attr)}\b|^\s+{re.escape(attr)}\s*:"
        assert re.search(pattern, sources, re.MULTILINE), (field, attr)
    for attr in contract._DERIVED:
        assert isinstance(getattr(TrtllmAttentionMetadata, attr, None), property), attr


def test_state_view_reads_and_writes_the_metadata():
    md = _metadata()
    state = contract.bind_fp4_mla_state(md)
    assert md.fp4_mla_state is state and state.metadata is md
    assert contract.bind_fp4_mla_state(md) is state
    assert state.generation_lengths_num_tokens == -1
    assert state.packed_plan_key is None
    state.packed_plan_key = ("plan", 8)
    assert md._fp4_mla_packed_plan_key == ("plan", 8)
    md.fp4_mla_generation_lengths_num_seqs = 3
    assert state.generation_lengths_num_seqs == 3
    state.prequantized_q_rows_per_seq = 64
    assert md._fp4_mla_prequantized_q_rows_per_seq == 64
    with pytest.raises(AttributeError):
        _ = state.no_such_field
    with pytest.raises(AttributeError):
        state.no_such_field = 1


def test_state_view_is_none_without_fp4_mla_cache():
    md = _metadata()
    md.high_precision_kv_pool = None
    assert contract.bind_fp4_mla_state(md) is None
    assert md.fp4_mla_state is None


def test_backend_resets_reach_the_targets_memo_between_same_shape_steps():
    """Two consecutive generation steps of the same shape: what the target memoized for the
    first (lengths, packed plan, capture record) is reset by this tree's step update."""
    md = _metadata()
    state = contract.bind_fp4_mla_state(md)
    for step in range(2):
        assert state.generation_lengths_num_tokens == -1, step
        assert state.generation_lengths_num_seqs == -1, step
        assert state.generation_lengths_num_contexts == -1, step
        assert state.generation_lengths_capture_recorded is False, step
        assert state.packed_plan_key is None, step
        # The target's step: memoize this step's lengths and plan.
        state.generation_lengths_num_tokens = 8
        state.generation_lengths_num_seqs = 1
        state.generation_lengths_num_contexts = 0
        state.generation_lengths_capture_recorded = True
        state.packed_plan_key = (1, 8)
        # This tree's update before the next step (on_update_kv_lens / update_for_spec_dec).
        TrtllmAttentionMetadata._update_fp4_mla_append_metadata(md)


def test_cuda_graph_metadata_copy_gets_its_own_view():
    """CUDA-graph metadata is a shallow copy of the eager metadata: binding gives the copy a view
    of its own fields and its own workspaces."""
    eager = _metadata()
    eager_state = contract.bind_fp4_mla_state(eager)
    eager_state.workspaces["scratch"] = torch.empty(4)
    graph = copy.copy(eager)
    assert graph.fp4_mla_state is eager_state
    graph_state = contract.bind_fp4_mla_state(graph)
    assert graph_state is not eager_state and graph_state.metadata is graph
    assert graph_state.workspaces == {}
    graph_state.packed_plan_key = ("graph",)
    assert graph._fp4_mla_packed_plan_key == ("graph",)
    assert eager._fp4_mla_packed_plan_key is None
    assert contract.bind_fp4_mla_state(eager) is eager_state


def test_workspace_grows_on_demand_and_keeps_capacity():
    md = _metadata()
    contract.bind_fp4_mla_state(md)
    cpu = torch.device("cpu")
    a = contract._ensure_workspace_tensor(md, "w", (2, 3), torch.float32, cpu, shared=True)
    assert a.shape == (2, 3) and a.is_contiguous()
    b = contract._ensure_workspace_tensor(md, "w", (1, 4), torch.float32, cpu, shared=False)
    assert b.data_ptr() == a.data_ptr() and b.shape == (1, 4)
    c = contract._ensure_workspace_tensor(
        md, "w", (2, 2), torch.float32, cpu, shared=True, capacity_numel=64
    )
    assert md.fp4_mla_state.workspaces["w"].numel() == 64 and c.shape == (2, 2)
    d = contract._ensure_workspace_tensor(md, "w", (4, 16), torch.float32, cpu, shared=True)
    assert d.data_ptr() == c.data_ptr()
    e = contract._ensure_workspace_tensor(md, "w", (4, 16), torch.int32, cpu, shared=True)
    assert e.dtype == torch.int32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to capture a CUDA graph")
def test_workspace_refuses_to_allocate_while_capturing():
    md = _metadata()
    contract.bind_fp4_mla_state(md)
    device = torch.device("cuda", torch.cuda.current_device())
    contract._ensure_workspace_tensor(md, "w", (16,), torch.float32, device, shared=True)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        with pytest.raises(ValueError, match="while capturing"):
            with torch.cuda.graph(graph, stream=stream):
                contract._ensure_workspace_tensor(
                    md, "w", (1024,), torch.float32, device, shared=True
                )


# ---------------------------------------------------------------------------- MXFP8 tactics


def _base(mma_m, swap_ab=False, use_prefetch=False):
    tiler_m, inst_m = mma_m
    return ("base", (tiler_m, 128, 128), (inst_m, 128, 32), (2, 1), swap_ab, use_prefetch)


def _k_split(variant, mma_m, k_split, swap_ab=False, use_prefetch=False):
    tiler_m, inst_m = mma_m
    return (
        variant,
        (tiler_m, 64, 128),
        (inst_m, 64, 32),
        (1, 1),
        swap_ab,
        use_prefetch,
        "static",
        "m",
        k_split,
    )


def _mixed(mma_m, swap_ab=False, use_prefetch=False):
    tiler_m, inst_m = mma_m
    return (
        "mixed_clusters",
        (tiler_m, 128, 128),
        (inst_m, 128, 32),
        (4, 2),
        (2, 1),
        swap_ab,
        use_prefetch,
        "m",
    )


@pytest.mark.parametrize(
    "tactic, m, kept",
    [
        (_base((128, 128)), 4, True),
        (_base((256, 256), swap_ab=True), 4, True),
        (_base((64, 64)), 4, False),
        (_base((512, 256), use_prefetch=True), 4, True),
        (_base((256, 256), use_prefetch=True), 4, False),
        (_base((512, 256), swap_ab=True, use_prefetch=True), 4, False),
        (_base((128, 128)) + ("static",), 4, True),
        (_base((128, 128)) + ("static", "m"), 4, True),
        (_mixed((128, 128)), 4, True),
        (_mixed((128, 128), swap_ab=True), 4, True),
        (_mixed((512, 256), use_prefetch=True), 4, True),
        (_mixed((512, 256), swap_ab=True, use_prefetch=True), 4, False),
        (_mixed((64, 64)), 4, False),
        (_k_split("splitk", (128, 128), 4), 32, True),
        (_k_split("splitk", (128, 128), 4), 256, True),
        (_k_split("splitk", (128, 128), 4), 512, False),
        (_k_split("splitk", (128, 128), 1), 512, True),
        (_k_split("splitk", (128, 128), 4, use_prefetch=True), 32, False),
        (_k_split("splitk", (512, 256), 2, use_prefetch=True), 32, True),
        (_k_split("streamk", (256, 256), 2), 8, True),
        (_k_split("streamk", (256, 256), 2), 1024, False),
        (("stationary", (128, 256, 128), (128, 256, 32), (2, 1), True, 2, 0), 4, False),
        (((128, 128, 128), (128, 128, 32), (2, 1), False, False), 4, False),
    ],
)
def test_mxfp8_tactic_filter_on_this_trees_tactics(tactic, m, kept):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.gemm import _mxfp8_gemm_ull as gemm

    assert gemm.keeps_tactic(tactic, m) is kept


# ---------------------------------------------------------------------------- inert shims


def test_attention_op_fallback_names_the_path():
    for phase, name in (
        (thop_attention.STANDARD, "standard"),
        (thop_attention.MLA_CONTEXT, "MLA context"),
        (thop_attention.MLA_GENERATION, "MLA generation"),
    ):
        with pytest.raises(NotImplementedError, match=name):
            thop_attention.thop_attention(attention_input_type=phase, q=None)


def test_step_inputs_copy_directly():
    pack = step_inputs.StepInputPack(torch.device("cpu"))
    assert pack.open is False and step_inputs.is_active(pack) is False
    dst = torch.zeros(4, dtype=torch.int32)
    src = torch.arange(4, dtype=torch.int32)
    step_inputs.copy_(dst, src)
    assert torch.equal(dst, src)
    step_inputs.copy_metadata_(dst, src + 1)
    assert torch.equal(dst, src + 1)


def test_runtime_hooks_declaration_builds():
    hooks = dataclasses.replace(
        runtime.DEFAULT_RUNTIME_HOOKS,
        kv_cache_manager_cls=object,
        decode_prologue=print,
        pack_step_inputs=True,
        pack_spec_rng_uploads=True,
    )
    assert hooks.kv_cache_manager_cls is object and hooks.pack_step_inputs
    with pytest.raises(dataclasses.FrozenInstanceError):
        hooks.pack_step_inputs = False


def test_full_row_mapping_refuses_attention_dp():
    mapping = Mapping(world_size=1, rank=0, tp_size=1)
    assert compat.mapping_for_full_rows(mapping) is mapping
    dp = Mapping(world_size=2, rank=0, tp_size=2, enable_attention_dp=True)
    with pytest.raises(ValueError, match="attention DP"):
        compat.mapping_for_full_rows(dp)


def test_sm_family():
    assert compat.is_sm_120f(120) and compat.is_sm_120f(121)
    assert not compat.is_sm_120f(107) and not compat.is_sm_120f(100)
    assert compat._RNG_SLOT_SPAN == 32

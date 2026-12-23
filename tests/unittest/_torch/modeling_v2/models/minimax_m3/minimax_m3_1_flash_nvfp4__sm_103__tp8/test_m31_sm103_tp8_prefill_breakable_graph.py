# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Breakable prefill CUDA graphs on the MiniMax-M3.1-Flash sm_103 tp8 ModelCore: the feature declarations and the
prefill attention's eager boundary, with the kernels stubbed (CPU tensors). Host-side checks; importing the ModelCore
loads its native library, so the test runs where that library is built.

* `prefill_cuda_graph_backend='breakable'` is served by both step targets; `piecewise` is not;
* under a breakable graph a layer projects QKV without deferral and hands it to the eager boundary, and the o_proj
  reads the boundary's output buffer; without one the layer runs as before;
* the boundary reads the live row count from the step's attention metadata: the producer sees `packed[:live]` and
  `position_ids[..., :live]` with the step's caches and early trigger, the MSA backend `q` / index-q / `output[:live]`;
  more live rows than the step, or caches no producer takes, raise.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._native import NoTarget
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8"

HEADS, HEAD_DIM, ROWS, LIVE = 8, 128, 16, 11
PACKED = 1536  # the packed five-way projection width; the stubs only pass it through
HIDDEN = 3072
EARLY = object()


@pytest.fixture(scope="module")
def modeling():
    try:
        return importlib.import_module(f"{_PKG}.modeling")
    except NoTarget as no_target:
        pytest.skip(str(no_target))


class _Stop(Exception):
    pass


def _core():
    return SimpleNamespace(
        heads=HEADS,
        head_dim=HEAD_DIM,
        attn={1: "attn1"},
        inv_kv_scales={1: "inv1"},
        kv_scales={1: "kvs1"},
    )


def _md(num_tokens=LIVE):
    return SimpleNamespace(
        num_contexts=1,
        num_ctx_tokens=num_tokens,
        num_tokens=num_tokens,
        kv_cache_manager="kv",
        msa_idx_k_cache="idx",
        msa_out_cache_loc="loc",
    )


def _step(md):
    return {
        "num_tokens": md.num_tokens,
        "kv_cache_manager": md.kv_cache_manager,
        "msa_idx_k_cache": md.msa_idx_k_cache,
        "msa_out_cache_loc": md.msa_out_cache_loc,
        "metadata": md,
    }


@pytest.fixture
def stubs(modeling, monkeypatch):
    calls = {"eager": [], "linear": [], "producer": [], "msa": [], "tsel": [], "gqamix": []}

    def eager(*args):
        calls["eager"].append(args)

    def linear(core, x, wk, sk, push=None, defer=False):
        calls["linear"].append((wk, x, defer))
        n = PACKED if wk.endswith("_qkv_w") else HIDDEN
        return torch.zeros(x.shape[0], n, dtype=torch.bfloat16), False

    def producer(
        core,
        i,
        packed,
        position_ids,
        manager,
        idx_cache,
        out_loc,
        deferred=None,
        early_trigger=True,
    ):
        calls["producer"].append(
            (i, packed, position_ids, (manager, idx_cache, out_loc, deferred), early_trigger)
        )
        rows = packed.shape[0]
        return torch.zeros(rows, HEADS * HEAD_DIM), torch.zeros(rows, HEAD_DIM)

    def msa(attn, q, k, v, idx_q, md, output, sparse, inv_scale, scale):
        calls["msa"].append((attn, q, k, v, idx_q, md, output, sparse, inv_scale, scale))

    monkeypatch.setattr(modeling, "_BCG_TARGETS", {})
    monkeypatch.setattr(modeling, "_prefill_attention_eager", eager)
    monkeypatch.setattr(modeling, "_linear", linear)
    monkeypatch.setattr(modeling, "_sparse_qkv_producer", producer)
    monkeypatch.setattr(modeling, "_producer_early_trigger", lambda step: EARLY)
    monkeypatch.setattr(modeling, "m3_msa_attention", msa)
    monkeypatch.setattr(modeling, "_tsel_register", calls["tsel"].append)
    monkeypatch.setattr(modeling, "_gqamix_register", calls["gqamix"].append)
    return calls


def _brk(modeling, monkeypatch, on: bool):
    monkeypatch.setattr(modeling, "is_in_breakable_cuda_graph", lambda: on)


def _target(modeling):
    target = modeling.PrefillTarget(_core())
    target._contract_pending = False
    return target


@pytest.mark.parametrize(
    "backend, compiles_decode, served",
    [
        (PrefillCudaGraphBackend.BREAKABLE, False, True),
        (PrefillCudaGraphBackend.PIECEWISE, False, False),
        (PrefillCudaGraphBackend.PIECEWISE, True, False),
    ],
)
def test_breakable_prefill_graphs_are_declared_on_both_step_targets(
    modeling, backend, compiles_decode, served
):
    feature = PrefillCudaGraph(backend, False, compiles_decode)
    targets = (modeling.PrefillTarget, modeling.DecodeTarget)
    assert all(PrefillCudaGraph._serves(t, feature) for t in targets) is served
    assert modeling.ModelingV2MiniMaxM31FlashNvfp4Sm103Tp8.step_targets == targets


def test_the_target_registers_under_its_key(modeling, stubs):
    target = _target(modeling)
    assert target._bcg_key == f"m31_tp8_prefill_{id(target)}"
    assert modeling._BCG_TARGETS[target._bcg_key] is target


def test_the_eager_boundary_wraps_the_attention_boundary(modeling):
    assert modeling._prefill_attention_eager.__wrapped__ is modeling._prefill_attention_boundary


def test_forward_runs_under_a_breakable_graph(modeling, stubs, monkeypatch):
    """The refusal is gone: the forward reaches the step's metadata projection."""
    _brk(modeling, monkeypatch, True)
    target = _target(modeling)

    def stop(md):
        raise _Stop()

    monkeypatch.setattr(target, "step_args", stop)
    with pytest.raises(_Stop):
        target.forward(_md(), None, None, None, None, None)


def test_a_layer_hands_the_projection_to_the_eager_boundary(modeling, stubs, monkeypatch):
    _brk(modeling, monkeypatch, True)
    target = _target(modeling)
    hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    pos = torch.arange(ROWS)
    out, pushed = target._attention(1, pos, hidden, _step(_md()))
    assert len(stubs["eager"]) == 1 and not stubs["producer"] and not stubs["msa"]
    packed, position_ids, output, key, i = stubs["eager"][0]
    assert packed.shape == (ROWS, PACKED) and position_ids is pos
    assert output.shape == (ROWS, HEADS * HEAD_DIM) and output.dtype == torch.bfloat16
    assert key == target._bcg_key and i == 1
    # The QKV projection is not deferred; the o_proj reads the boundary's output buffer.
    assert stubs["linear"][0][0] == "l1_qkv_w" and stubs["linear"][0][2] is False
    assert stubs["linear"][-1][0] == "l1_o_w" and stubs["linear"][-1][1] is output
    assert out.shape == (ROWS, HIDDEN) and pushed is False


def test_without_a_breakable_graph_a_layer_runs_as_before(modeling, stubs, monkeypatch):
    _brk(modeling, monkeypatch, False)
    target = _target(modeling)
    hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    pos = torch.arange(ROWS)
    md = _md()
    target._attention(1, pos, hidden, _step(md))
    assert not stubs["eager"]
    wk, _, defer = stubs["linear"][0]
    assert wk == "l1_qkv_w" and defer is True
    i, packed, position_ids, caches, early = stubs["producer"][0]
    assert i == 1 and packed.shape[0] == ROWS and position_ids is pos
    assert caches == ("kv", "idx", "loc", None) and early is EARLY
    attn, q, k, v, idx_q, md_seen, output, sparse, inv_scale, scale = stubs["msa"][0]
    assert attn == "attn1" and [t.shape[0] for t in (q, idx_q, output)] == [LIVE] * 3
    assert k is None and v is None and md_seen is md and sparse is True
    assert (inv_scale, scale) == ("inv1", "kvs1")
    assert stubs["tsel"] == ["attn1"] and stubs["gqamix"] == ["attn1"]


def _boundary(modeling, monkeypatch, md, packed, pos, output):
    target = _target(modeling)
    extra = {"attention_metadata": lambda: md}
    monkeypatch.setattr(modeling, "get_model_extra_attrs", lambda: extra)
    modeling._prefill_attention_boundary(packed, pos, output, target._bcg_key, 1)


def test_the_boundary_runs_the_producer_and_backend_over_the_live_rows(
    modeling, stubs, monkeypatch
):
    md = _md()
    packed = torch.zeros(ROWS, PACKED, dtype=torch.bfloat16)
    pos = torch.arange(ROWS).view(1, ROWS)
    output = torch.zeros(ROWS, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    _boundary(modeling, monkeypatch, md, packed, pos, output)
    i, packed_seen, pos_seen, caches, early = stubs["producer"][0]
    assert i == 1 and packed_seen.shape == (LIVE, PACKED) and pos_seen.shape == (1, LIVE)
    assert caches == ("kv", "idx", "loc", None) and early is EARLY
    attn, q, k, v, idx_q, md_seen, out_seen, sparse, inv_scale, scale = stubs["msa"][0]
    assert attn == "attn1" and q.shape[0] == LIVE and idx_q.shape[0] == LIVE
    assert k is None and v is None and md_seen is md and out_seen.shape[0] == LIVE
    assert out_seen.data_ptr() == output.data_ptr()
    assert sparse is True and (inv_scale, scale) == ("inv1", "kvs1")
    assert stubs["tsel"] == ["attn1"] and stubs["gqamix"] == ["attn1"]


def test_the_attention_core_writes_a_given_output_buffer(modeling, stubs):
    target = _target(modeling)
    q = torch.zeros(ROWS, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    output = torch.zeros(ROWS, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    assert target._attention_core(1, q, None, None, None, _step(_md()), output) is output
    assert stubs["msa"][0][6].data_ptr() == output.data_ptr()


def test_the_boundary_refuses_more_live_rows_than_the_step(modeling, stubs, monkeypatch):
    packed = torch.zeros(ROWS, PACKED, dtype=torch.bfloat16)
    output = torch.zeros(ROWS, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="exceed"):
        _boundary(modeling, monkeypatch, _md(num_tokens=ROWS + 1), packed, None, output)
    assert not stubs["producer"] and not stubs["msa"]


def test_the_boundary_refuses_caches_no_producer_takes(modeling, stubs, monkeypatch):
    monkeypatch.setattr(modeling, "_sparse_qkv_producer", lambda *a, **k: None)
    packed = torch.zeros(ROWS, PACKED, dtype=torch.bfloat16)
    output = torch.zeros(ROWS, HEADS * HEAD_DIM, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="no horizontal producer"):
        _boundary(modeling, monkeypatch, _md(), packed, None, output)
    assert not stubs["msa"]

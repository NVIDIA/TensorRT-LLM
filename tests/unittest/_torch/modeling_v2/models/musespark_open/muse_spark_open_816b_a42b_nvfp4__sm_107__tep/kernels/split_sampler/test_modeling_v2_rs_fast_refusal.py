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
# ruff: noqa: E501
"""rs_fast (``MUSESPARK_OPEN_RSOPT_FAST``, ``kernels/split_sampler/target_head.py``) leaves the steps it does not implement
to the built-in rejection body.

The built-in body has two options that rs_fast does not implement, both default off:
* joint block verification (``TRTLLM_SPEC_BLOCK_VERIFICATION=1``);
* compact draft rows (``TRTLLM_RS_COMPACT_DRAFT_PROBS=1``), whose ``DeferredDraftProbs`` is not a tensor and has
  no strides.

The tests pin that rs_fast refuses both, with distinct refusal reasons:
* on the dense path, where the deferred rows previously raised ``AttributeError`` in the shape check;
* on the compact-q path (``MUSESPARK_OPEN_RSOPT_COMPACT_Q``).
They also pin that a dense FP32 decode step with both options off is still taken.

rs_fast applies temperature, top_k, min_p and top_p (filtered batches, ``SpecMetadata.has_sampling_filters``, take
``rsx_b1.row_params_f``): a filtered batch is taken on both paths, as long as the flag is a CUDA graph key field (it
decides which row-parameter op the captured graph holds); without the key field every batch goes to the built-in
body, and so does a batch whose metadata lacks the flag (an older interface.py). ``batch_has_sampling_filters`` and
``set_sampling_filters_in_graph_key`` (``speculative/interface.py``) are pinned the same way, from source.

The refusal functions are executed from the module's source with stand-ins, so the tests need neither torch
nor a GPU.
"""

import ast
import importlib
import os
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_TARGET_HEAD = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep/kernels/split_sampler/target_head.py"
)
_BV_MODULE = "tensorrt_llm._torch.speculative.block_verification"
_BV_ENV = "TRTLLM_SPEC_BLOCK_VERIFICATION"
_INTERFACE = _ROOT / "tensorrt_llm/_torch/speculative/interface.py"
_ITF_MODULE = "tensorrt_llm._torch.speculative.interface"
_FUNCTIONS = (
    "_rsf_a4_plain",
    "_rsf_block_verification",
    "_rsf_filter_refusal",
    "_rsf_refusal",
    "_rsf_rejection",
    "_rsf_rejection_deferred",
)
_VOCAB = 65536
_K = 3
_BATCH = 2


class _Tensor:
    """Stand-in for a dense ``torch.Tensor``: the attributes rs_fast's shape check reads."""

    def __init__(self, shape, dtype="float32"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = "cpu"

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return True

    def stride(self, dim):
        strides = [1] * len(self.shape)
        for i in range(len(self.shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * self.shape[i + 1]
        return strides[dim]


class _DeferredDraftProbs:
    """Stand-in for ``compact_draft_probs.DeferredDraftProbs``: ``shape`` and ``dim()``, no tensor, no strides."""

    def __init__(self, rows, draft_len, vocab):
        self.shape = (rows, draft_len, vocab)

    def dim(self):
        return 3


class _DeferredQ:
    """Stand-in for rs_fast's own compact-q ``_RsfDeferredQ``; ``gather`` returns the dense rows."""

    def __init__(self, dense):
        self.dense = dense
        self.vocab = dense.shape[-1]
        self.draft_len = dense.shape[1]

    def gather(self):
        return self.dense


class _Taken(Exception):
    """Raised by the ``_rsf_counters`` stand-in: the compact-q body got past every refusal (rs_fast takes the step)."""


def _taken(device):
    raise _Taken()


def _load(orig):
    """rs_fast's refusal functions, executed from target_head.py's source against stand-ins."""
    if not _TARGET_HEAD.is_file():
        pytest.skip(f"{_TARGET_HEAD} not in this tree")
    tree = ast.parse(_TARGET_HEAD.read_text())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _FUNCTIONS]
    assert sorted(n.name for n in wanted) == sorted(_FUNCTIONS)
    namespace = {
        "torch": types.SimpleNamespace(Tensor=_Tensor, bfloat16="bfloat16", float32="float32"),
        "_RSF": {"orig": orig, "counters": None, "refusals": {}, "snap": None, "snap_t": 0.0},
        "_RsfDeferredQ": _DeferredQ,
        "_rsf_snapshot": lambda: None,
        "_rsf_counters": _taken,
    }
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_TARGET_HEAD), "exec"), namespace)
    return namespace


@pytest.fixture
def block_verification(monkeypatch):
    """Sets ``TRTLLM_SPEC_BLOCK_VERIFICATION``. The built-in module decides when it imports here; otherwise a
    stand-in with its rule (``== "1"``) does."""
    try:
        importlib.import_module(_BV_MODULE)
    except Exception:  # no torch / triton / bindings on this runner
        stand_in = types.ModuleType(_BV_MODULE)
        stand_in.block_verification_enabled = lambda: os.environ.get(_BV_ENV, "0") == "1"
        monkeypatch.setitem(sys.modules, _BV_MODULE, stand_in)

    def set_enabled(on):
        if on:
            monkeypatch.setenv(_BV_ENV, "1")
        else:
            monkeypatch.delenv(_BV_ENV, raising=False)

    return set_enabled


@pytest.fixture(autouse=True)
def filters_keyed(monkeypatch):
    """A stand-in for ``speculative.interface``'s ``sampling_filters_in_graph_key`` (on, as rs_fast's install sets it);
    returns a setter."""
    state = {"on": True}
    stand_in = types.ModuleType(_ITF_MODULE)
    stand_in.sampling_filters_in_graph_key = lambda: state["on"]
    monkeypatch.setitem(sys.modules, _ITF_MODULE, stand_in)

    def set_keyed(on):
        state["on"] = on

    return set_keyed


def _step(has_sampling_filters=False):
    """A pure decode step rs_fast takes: FP32 2D logits, dense [batch, K, vocab] draft rows, fused mode, and (by
    default) no top_k / min_p filter."""
    logits = _Tensor((_BATCH * (_K + 1), _VOCAB))
    draft_tokens = _Tensor((_BATCH, _K), "int64")
    meta = types.SimpleNamespace(
        is_ragged_verify=False,
        advanced_sampling_mode=types.SimpleNamespace(is_fused=True),
        has_sampling_filters=has_sampling_filters,
    )
    return logits, draft_tokens, meta


def _recording_orig(calls):
    def orig(self, logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata):
        calls.append(draft_probs)
        return "built-in"

    return orig


def test_dense_step_taken_with_both_options_off(block_verification):
    block_verification(False)
    ns = _load(_recording_orig([]))
    logits, draft_tokens, meta = _step()
    dense = _Tensor((_BATCH, _K, _VOCAB))
    assert ns["_rsf_refusal"](logits, draft_tokens, dense, 0, _BATCH, meta) is None


def test_block_verification_refused_to_the_built_in_body(block_verification):
    block_verification(True)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step()
    dense = _Tensor((_BATCH, _K, _VOCAB))
    assert ns["_rsf_refusal"](logits, draft_tokens, dense, 0, _BATCH, meta) == "block_verification"
    assert ns["_rsf_rejection"](None, logits, draft_tokens, dense, 0, _BATCH, meta) == "built-in"
    assert calls == [dense]
    assert ns["_RSF"]["refusals"] == {"block_verification": 1}


def test_deferred_draft_probs_refused_without_attribute_error(block_verification):
    block_verification(False)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step()
    deferred = _DeferredDraftProbs(_BATCH, _K, _VOCAB)
    assert (
        ns["_rsf_refusal"](logits, draft_tokens, deferred, 0, _BATCH, meta)
        == "deferred_draft_probs"
    )
    assert ns["_rsf_rejection"](None, logits, draft_tokens, deferred, 0, _BATCH, meta) == "built-in"
    assert calls == [deferred]
    assert ns["_RSF"]["refusals"] == {"deferred_draft_probs": 1}


def test_compact_q_step_refused_under_block_verification(block_verification):
    block_verification(True)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step()
    dense = _Tensor((_BATCH, _K, _VOCAB))
    dq = _DeferredQ(dense)
    assert ns["_rsf_rejection"](None, logits, draft_tokens, dq, 0, _BATCH, meta) == "built-in"
    assert calls == [dense]
    assert ns["_RSF"]["refusals"] == {"block_verification": 1}


# ---- sampling filters (top_k / min_p) -------------------------------------------------------------------------------


def test_filtered_dense_step_taken(block_verification):
    """top_k / min_p (keyed): rs_fast applies them itself (row_params_f), so the dense step passes every refusal."""
    block_verification(False)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step(has_sampling_filters=True)
    dense = _Tensor((_BATCH, _K, _VOCAB))
    assert ns["_rsf_refusal"](logits, draft_tokens, dense, 0, _BATCH, meta) is None
    assert calls == []


def test_filtered_compact_q_step_taken(block_verification):
    """top_k / min_p (keyed): the compact-q body passes every refusal and reaches the rs_fast chain."""
    block_verification(False)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step(has_sampling_filters=True)
    dq = _DeferredQ(_Tensor((_BATCH, _K, _VOCAB)))
    with pytest.raises(_Taken):
        ns["_rsf_rejection"](None, logits, draft_tokens, dq, 0, _BATCH, meta)
    assert calls == []
    assert ns["_RSF"]["refusals"] == {}


def test_unfiltered_compact_q_step_taken(block_verification):
    """No filter: the compact-q body passes every refusal and reaches the rs_fast chain (the counters call)."""
    block_verification(False)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step(has_sampling_filters=False)
    dq = _DeferredQ(_Tensor((_BATCH, _K, _VOCAB)))
    with pytest.raises(_Taken):
        ns["_rsf_rejection"](None, logits, draft_tokens, dq, 0, _BATCH, meta)
    assert calls == []
    assert ns["_RSF"]["refusals"] == {}


def test_unkeyed_filters_refuse_every_step(block_verification, filters_keyed):
    """Without the flag in the graph key the host cannot see the filters: every step goes to the built-in body."""
    block_verification(False)
    filters_keyed(False)
    calls = []
    ns = _load(_recording_orig(calls))
    logits, draft_tokens, meta = _step(has_sampling_filters=False)
    dense = _Tensor((_BATCH, _K, _VOCAB))
    assert (
        ns["_rsf_refusal"](logits, draft_tokens, dense, 0, _BATCH, meta)
        == "sampling filters not keyed"
    )
    dq = _DeferredQ(dense)
    assert ns["_rsf_rejection"](None, logits, draft_tokens, dq, 0, _BATCH, meta) == "built-in"
    assert calls == [dense]


def test_missing_flag_refused(block_verification):
    block_verification(False)
    ns = _load(_recording_orig([]))
    logits, draft_tokens, meta = _step()
    del meta.has_sampling_filters
    dense = _Tensor((_BATCH, _K, _VOCAB))
    assert ns["_rsf_refusal"](logits, draft_tokens, dense, 0, _BATCH, meta) == "sampling filters"


# ---- interface.py: which batches carry the flag ---------------------------------------------------------------------

_INT32_MAX = 2**31 - 1


def _load_interface():
    if not _INTERFACE.is_file():
        pytest.skip(f"{_INTERFACE} not in this tree")
    tree = ast.parse(_INTERFACE.read_text())
    names = {
        "set_sampling_filters_in_graph_key",
        "sampling_filters_in_graph_key",
        "sampling_filters_count_top_p",
        "batch_has_sampling_filters",
    }
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in wanted) == sorted(names)
    torch_stub = types.SimpleNamespace(
        int32="int32", iinfo=lambda dtype: types.SimpleNamespace(max=_INT32_MAX)
    )
    namespace = {
        "torch": torch_stub,
        "_SAMPLING_FILTERS_IN_KEY": False,
        "_SAMPLING_FILTERS_COUNT_TOP_P": True,
        "_SAMPLING_FILTERS_STEP_HOOK": None,
    }
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_INTERFACE), "exec"), namespace)
    return namespace


def _row(top_k=_INT32_MAX, top_p=1.0, min_p=0.0):
    """One normalized (temperature, top_k, top_p, min_p, num_tokens) tuple; defaults are the neutral values."""
    return (0.7, top_k, top_p, min_p, 8)


@pytest.mark.parametrize(
    "rows, with_top_p, without_top_p",
    [
        ([_row()], False, False),
        ([_row(top_k=0)], False, False),
        ([_row(top_k=_VOCAB)], False, False),
        ([_row(top_k=_VOCAB + 1)], False, False),
        ([_row(top_k=50)], True, True),
        ([_row(top_k=_VOCAB - 1)], True, True),
        ([_row(min_p=0.05)], True, True),
        ([_row(top_p=0.9)], True, False),
        ([_row(), _row(top_k=50)], True, True),
        ([_row(top_p=0.95), _row()], True, False),
    ],
)
def test_batch_has_sampling_filters(rows, with_top_p, without_top_p):
    ns = _load_interface()
    assert ns["batch_has_sampling_filters"](rows, _VOCAB) is with_top_p
    assert ns["batch_has_sampling_filters"](rows, _VOCAB, True) is with_top_p
    assert ns["batch_has_sampling_filters"](rows, _VOCAB, False) is without_top_p


def test_set_sampling_filters_in_graph_key_unions_callers():
    ns = _load_interface()
    hook = object()
    # rs_fast's install (top_p not counted), then rs_e2's setup (top_p counted, with its hook): the union.
    ns["set_sampling_filters_in_graph_key"](True, count_top_p=False)
    assert ns["sampling_filters_in_graph_key"]() and not ns["sampling_filters_count_top_p"]()
    ns["set_sampling_filters_in_graph_key"](True, step_hook=hook)
    assert ns["sampling_filters_count_top_p"]() and ns["_SAMPLING_FILTERS_STEP_HOOK"] is hook
    # A later narrower caller neither narrows the set nor drops the hook.
    ns["set_sampling_filters_in_graph_key"](True, count_top_p=False)
    assert ns["sampling_filters_count_top_p"]() and ns["_SAMPLING_FILTERS_STEP_HOOK"] is hook
    ns["set_sampling_filters_in_graph_key"](False)
    assert not ns["sampling_filters_in_graph_key"]()
    assert ns["sampling_filters_count_top_p"]() and ns["_SAMPLING_FILTERS_STEP_HOOK"] is None

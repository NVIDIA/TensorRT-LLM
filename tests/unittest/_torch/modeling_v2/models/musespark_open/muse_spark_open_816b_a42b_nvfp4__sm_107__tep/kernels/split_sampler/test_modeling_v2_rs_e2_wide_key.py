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
"""The wide sampling-filter graph-key bit (``SpecMetadata.has_wide_sampling_filters``).

rs_e2 applies filtered rows whose support is a short top-k list (1 <= top_k <= cap, any top_p / min_p on top). A batch
with a request that filters without such a top_k is "wide": rs_e2 hands it to rs_fast. The choice is made on the host
from the flag, so the flag is a CUDA graph key field, and the runner captures the wide graphs as a separate set.

Pinned here, from source (no torch, no GPU):
* ``batch_has_wide_sampling_filters``'s row rule, and that a wide batch is always a filtered one;
* ``set_wide_sampling_filters_kcap`` needs the filter key with top_p counted, and the filter key's reset clears it;
* the key builder and ``KeyType`` carry the bit;
* the runner's wide warmup params are wide, its filtered warmup params are not, and the no-filter params are unfiltered.
"""

import ast
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_INTERFACE = _ROOT / "tensorrt_llm/_torch/speculative/interface.py"
_GRAPH_RUNNER = _ROOT / "tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py"
_RUNNER = _ROOT / "tensorrt_llm/_torch/pyexecutor/engine/runners/decoder/runner.py"
_INT32_MAX = 2**31 - 1
_VOCAB = 202048
_KCAP = 64


def _load_interface():
    if not _INTERFACE.is_file():
        pytest.skip(f"{_INTERFACE} not in this tree")
    tree = ast.parse(_INTERFACE.read_text())
    names = {
        "set_sampling_filters_in_graph_key",
        "sampling_filters_in_graph_key",
        "sampling_filters_count_top_p",
        "batch_has_sampling_filters",
        "set_wide_sampling_filters_kcap",
        "wide_sampling_filters_kcap",
        "batch_has_wide_sampling_filters",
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
        "_SAMPLING_FILTERS_WIDE_KCAP": 0,
    }
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_INTERFACE), "exec"), namespace)
    return namespace


def _row(top_k=_INT32_MAX, top_p=1.0, min_p=0.0):
    """One normalized (temperature, top_k, top_p, min_p, num_tokens) tuple; defaults are the neutral values."""
    return (0.7, top_k, top_p, min_p, 8)


_CASES = [
    # rows, wide
    ([_row()], False),  # unfiltered
    ([_row(top_k=0)], False),  # top_k disabled (0), no other filter
    ([_row(top_k=_VOCAB)], False),  # top_k disabled (>= vocab)
    ([_row(top_k=64)], False),  # generation_config auto
    ([_row(top_k=1)], False),
    ([_row(top_k=64, top_p=0.95)], False),
    ([_row(top_k=64, top_p=0.9, min_p=0.05)], False),
    ([_row(top_k=50, top_p=0.9, min_p=0.05)], False),  # the runner's filtered warmup params
    ([_row(top_k=65)], True),  # above the cap
    ([_row(top_k=1000)], True),
    ([_row(top_k=_VOCAB - 1)], True),
    ([_row(top_p=0.95)], True),  # top_p only
    ([_row(min_p=0.05)], True),  # min_p only
    ([_row(top_k=0, top_p=0.9)], True),  # top_k disabled + top_p
    ([_row(top_k=_VOCAB, min_p=0.05)], True),
    ([_row(top_p=0.9, min_p=0.05)], True),  # the runner's wide warmup params
    ([_row(top_k=64), _row()], False),  # filtered + unfiltered rows
    ([_row(top_k=64), _row(top_p=0.95)], True),  # one wide row makes the batch wide
    ([_row(), _row(top_k=2000)], True),
]


@pytest.mark.parametrize("rows, wide", _CASES)
def test_batch_has_wide_sampling_filters(rows, wide):
    ns = _load_interface()
    assert ns["batch_has_wide_sampling_filters"](rows, _VOCAB, _KCAP) is wide
    # Off (cap 0): never wide.
    assert ns["batch_has_wide_sampling_filters"](rows, _VOCAB, 0) is False
    # Wide implies filtered (top_p counted, as rs_e2 keys it).
    if wide:
        assert ns["batch_has_sampling_filters"](rows, _VOCAB, True) is True


def test_wide_cap_boundary():
    ns = _load_interface()
    f = ns["batch_has_wide_sampling_filters"]
    assert f([_row(top_k=_KCAP)], _VOCAB, _KCAP) is False
    assert f([_row(top_k=_KCAP + 1)], _VOCAB, _KCAP) is True
    assert f([_row(top_k=128)], _VOCAB, 128) is False
    # Unknown vocabulary (<= 0): every positive top_k below INT32_MAX counts as a top_k.
    assert f([_row(top_k=_VOCAB)], 0, _KCAP) is True
    assert f([_row(top_k=_INT32_MAX)], 0, _KCAP) is False


def test_set_wide_sampling_filters_kcap_needs_counted_filter_key():
    ns = _load_interface()
    with pytest.raises(RuntimeError):
        ns["set_wide_sampling_filters_kcap"](_KCAP)  # filter key off
    ns["set_sampling_filters_in_graph_key"](
        True, count_top_p=False
    )  # rs_fast alone: top_p not counted
    with pytest.raises(RuntimeError):
        ns["set_wide_sampling_filters_kcap"](_KCAP)
    ns["set_sampling_filters_in_graph_key"](True)  # rs_e2: top_p counted
    ns["set_wide_sampling_filters_kcap"](_KCAP)
    assert ns["wide_sampling_filters_kcap"]() == _KCAP
    with pytest.raises(ValueError):
        ns["set_wide_sampling_filters_kcap"](-1)
    ns["set_wide_sampling_filters_kcap"](0)  # off is always allowed
    assert ns["wide_sampling_filters_kcap"]() == 0
    ns["set_wide_sampling_filters_kcap"](_KCAP)
    ns["set_sampling_filters_in_graph_key"](False)  # the filter key's reset clears the cap
    assert ns["wide_sampling_filters_kcap"]() == 0


def _class_fields(path, cls):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return {
        s.target.id: s
        for s in node.body
        if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
    }


def test_key_type_and_spec_metadata_carry_the_bit():
    if not _GRAPH_RUNNER.is_file():
        pytest.skip(f"{_GRAPH_RUNNER} not in this tree")
    fields = _class_fields(_GRAPH_RUNNER, "KeyType")
    assert "has_wide_sampling_filters" in fields
    assert ast.literal_eval(fields["has_wide_sampling_filters"].value) is False
    # Appended after has_sampling_filters, so positional KeyType(*key) of older tuples keeps its meaning.
    names = list(fields)
    assert names.index("has_wide_sampling_filters") == names.index("has_sampling_filters") + 1
    src = _GRAPH_RUNNER.read_text()
    assert 'getattr(spec_metadata, "has_wide_sampling_filters", False)' in src
    assert "has_wide_sampling_filters=has_wide_sampling_filters" in src
    meta = _class_fields(_INTERFACE, "SpecMetadata")
    assert ast.literal_eval(meta["has_wide_sampling_filters"].value) is False
    assert "group_has_wide_sampling_filters" in meta


def _runner_capture_params():
    if not _RUNNER.is_file():
        pytest.skip(f"{_RUNNER} not in this tree")
    tree = ast.parse(_RUNNER.read_text())
    keep = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith("NON_GREEDY_") for t in n.targets
        ):
            keep.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name == "_non_greedy_capture_sampling_params":
            keep.append(n)
    ns = {
        "SamplingParams": lambda **kw: types.SimpleNamespace(
            **{"top_k": None, "top_p": None, "min_p": None, **kw}
        )
    }
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(_RUNNER), "exec"), ns)
    return ns


def _as_row(p):
    top_k = p.top_k if p.top_k is not None else _INT32_MAX
    return _row(
        top_k=top_k,
        top_p=1.0 if p.top_p is None else p.top_p,
        min_p=0.0 if p.min_p is None else p.min_p,
    )


@pytest.mark.parametrize("kcap", [_KCAP, 128, 32, 8])
def test_runner_warmup_params_land_in_their_graph_sets(kcap):
    itf = _load_interface()
    ns = _runner_capture_params()
    filtered = _as_row(ns["_non_greedy_capture_sampling_params"](kcap))
    wide = _as_row(ns["NON_GREEDY_WIDE_CAPTURE_SAMPLING_PARAMS"])
    plain = _as_row(ns["NON_GREEDY_NO_FILTER_CAPTURE_SAMPLING_PARAMS"])
    has, has_wide = itf["batch_has_sampling_filters"], itf["batch_has_wide_sampling_filters"]
    assert has([filtered], _VOCAB, True) and not has_wide([filtered], _VOCAB, kcap)
    assert has([wide], _VOCAB, True) and has_wide([wide], _VOCAB, kcap)
    assert not has([plain], _VOCAB, True) and not has_wide([plain], _VOCAB, kcap)


def test_runner_filtered_params_unchanged_without_cap():
    ns = _runner_capture_params()
    assert ns["_non_greedy_capture_sampling_params"](0) is ns["NON_GREEDY_CAPTURE_SAMPLING_PARAMS"]
    assert ns["_non_greedy_capture_sampling_params"](64) is ns["NON_GREEDY_CAPTURE_SAMPLING_PARAMS"]

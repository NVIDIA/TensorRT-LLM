# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dep8 gen lever ``dense_lt_rows`` (``kernels/dense_lt_algos.RESULTS_ROWS``): the extra GB300 cuBLASLt picks.

CPU: the table parses, every entry is a dep8 decode dense site at a verify step's row count (8 x B or 7 x B), none
overrides a ``RESULTS`` entry, the lever needs ``dense_lt_algos`` and asks for the extended table.
GPU (GB300 only): with the extended table loaded, every pick's ``F.linear`` is bitwise the call without TunableOp
(the served heuristic), on two inputs each, eagerly and under CUDA-graph capture.
"""

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    dense_lt_algos as lt,
)

#: (out_features, in_features) of the dep8 gen's dense BF16 GEMMs: qkv+gate, o_proj (and the drafter's), pooler,
#: unpooler, drafter qkv / gate_up / down / fc, the vocab head.
SITES = {
    (18432, 8192),
    (8192, 8192),
    (4096, 8192),
    (8192, 4096),
    (10240, 8192),
    (57344, 8192),
    (8192, 28672),
    (8192, 40960),
    (202048, 8192),
}
VERIFY_ROWS = {8 * b for b in range(1, 33)} | {7 * b for b in range(1, 33)}


def _shape(params):
    # tn_<n>_<m>_<k>_ld_<k>_<k>_<n>
    p = params.split("_")
    return int(p[1]), int(p[2]), int(p[3])


def test_rows_table_parses_and_names_decode_sites():
    rows = lt.entries(lt.RESULTS_ROWS)
    assert len(rows) == 17
    for op, params, algo in rows:
        assert op == "GemmTunableOp_BFloat16_TN"
        n, m, k = _shape(params)
        assert (n, k) in SITES, params
        assert m in VERIFY_ROWS, params
        assert params == f"tn_{n}_{m}_{k}_ld_{k}_{k}_{n}"
        assert "_splitk_1_" in algo, algo  # no split-K: the default's K order


def test_rows_table_never_overrides_the_base_table():
    base = {(op, params) for op, params, _ in lt.entries()}
    extra = [(op, params) for op, params, _ in lt.entries(lt.RESULTS_ROWS)]
    assert len(set(extra)) == len(extra)
    assert not base & set(extra)


def test_the_lever_needs_dense_lt_algos():
    assert "dense_lt_rows" in gen_levers.LEVERS
    assert gen_levers.LEVERS.index("dense_lt_rows") == gen_levers.LEVERS.index("dense_lt_algos") + 1
    with pytest.raises(ValueError, match="needs dense_lt_algos"):
        gen_levers.construct_gen_levers(object(), object(), None, {gen_levers.ENV: "dense_lt_rows"})


@pytest.mark.parametrize(
    "names,rows", [("dense_lt_algos", False), ("dense_lt_algos,dense_lt_rows", True)]
)
def test_construct_loads_the_extended_table_only_when_named(monkeypatch, names, rows):
    seen = []
    monkeypatch.setattr(gen_levers, "install_dense_lt_algos", lambda **kw: seen.append(kw))
    got = gen_levers.construct_gen_levers(object(), object(), None, {gen_levers.ENV: names})
    assert got == tuple(names.split(","))
    assert seen == [{"rows": rows}]


class _Tunable:
    """``torch.cuda.tunable`` stand-in: records the file it is given, returns its rows as results."""

    def __init__(self):
        self.text = None

    def enable(self, on):
        pass

    def tuning_enable(self, on):
        pass

    def record_untuned_enable(self, on):
        pass

    def write_file_on_exit(self, on):
        pass

    def read_file(self, path):
        self.text = open(path).read()
        return True

    def get_results(self):
        return [
            line.split(",")[:3]
            for line in self.text.splitlines()
            if line and not line.startswith("Validator")
        ]


@pytest.mark.parametrize("rows", [False, True])
def test_install_writes_the_extended_table_only_with_rows(rows):
    t = _Tunable()
    got = lt.install(tunable=t, capability=lt.CAPABILITY, rows=rows)
    assert len(got) == len(lt.entries()) + (17 if rows else 0)
    assert ("tn_18432_184_8192_ld_8192_8192_18432" in t.text) is rows


GB300 = torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == lt.CAPABILITY


@pytest.mark.skipif(not GB300, reason="the picks are GB300's cuBLASLt algorithms")
@pytest.mark.parametrize("entry", lt.entries(lt.RESULTS_ROWS), ids=lambda e: e[1])
@pytest.mark.parametrize("graph", [False, True])
def test_every_pick_is_bitwise_the_served_gemm(entry, graph):
    import torch.cuda.tunable as tunable
    import torch.nn.functional as F

    _, params, _ = entry
    n, m, k = _shape(params)
    g = torch.Generator(device="cuda").manual_seed(n + m)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    xs = [torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16) for _ in range(2)]

    def run():
        if not graph:
            return [F.linear(x, w) for x in xs]
        outs = [F.linear(x, w) for x in xs]  # warm the lookup outside the capture
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            outs = [F.linear(x, w) for x in xs]
        gr.replay()
        torch.cuda.synchronize()
        return outs

    tunable.enable(False)
    ref = [o.clone() for o in run()]
    try:
        lt.install(rows=True)
        got = run()
    finally:
        tunable.enable(False)
    for r, o in zip(ref, got):
        assert torch.equal(r.view(torch.int16), o.view(torch.int16)), params

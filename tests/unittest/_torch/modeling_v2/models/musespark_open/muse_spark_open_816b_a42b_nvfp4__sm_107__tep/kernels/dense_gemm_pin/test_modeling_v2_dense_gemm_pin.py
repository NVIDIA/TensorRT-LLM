# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the opt-in dense projection GEMM pin (``dense_gemm_pin``).

Host: the pinned row tables of every site and the install's site and shape checks. GPU (sm_107):
every site's pinned algorithms write the built-in ``F.linear``'s bits at every pinned row count,
eagerly and replayed from a CUDA graph, on several input / weight distributions; a ``Linear``
re-classed by ``install`` runs the pin only for the calls it takes and the built-in path for
every other call.
"""

import types

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep.kernels.dense_gemm_pin import (  # noqa: E501
    pin as pin_path,
)

ON_SM107 = torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == (10, 7)
needs_sm107 = pytest.mark.skipif(not ON_SM107, reason="the pin is validated on sm_107 only")

DEV = "cuda"
SITES = pin_path.SITE_ORDER


# ------------------------------------------------------------------------------------------ host
def test_pinned_rows_are_the_multiples_of_8_in_the_band():
    assert pin_path.pinned_rows(744, 768) == frozenset({744, 752, 760, 768})
    assert pin_path.pinned_rows(585, 600) == frozenset({592, 600})
    with pytest.raises(ValueError, match="520..768"):
        pin_path.pinned_rows(512, 768)
    with pytest.raises(ValueError, match="no multiple of 8"):
        pin_path.pinned_rows(745, 751)


def test_every_site_pins_split_k_1_bands_of_the_served_graphs():
    served = set(range(520, 545, 8)) | set(range(584, 673, 8)) | set(range(744, 769, 8))
    for site in SITES:
        table = pin_path.site_table(site)
        assert table and set(table) <= served, site
        for config in table.values():
            config = dict(config)
            assert (config["splitk"], config["red"], config["id"]) == (1, 0, 66), site
    assert set(pin_path.site_table("qkv")) == set(range(744, 769, 8))
    assert set(pin_path.site_table("unpool")) == set(range(584, 641, 8))
    assert set(pin_path.site_table("o_proj")) == set(range(584, 641, 8)) | set(range(744, 769, 8))
    with pytest.raises(ValueError, match="unknown site"):
        pin_path.site_table("router")


def _layer(index, qkv=None, o_proj=None, pooler=None, unpooler=None):
    return types.SimpleNamespace(
        layer_idx=index,
        self_attn=types.SimpleNamespace(qkv_proj=qkv, o_proj=o_proj),
        feed_forward=types.SimpleNamespace(pooler=pooler, unpooler=unpooler),
    )


def test_install_refuses_unknown_sites_and_wrong_modules_before_any_change():
    model = types.SimpleNamespace(layers=[_layer(0, qkv=torch.nn.Identity())])
    with pytest.raises(ValueError, match="non-empty subset"):
        pin_path.install(model, ("qkv", "router"))
    with pytest.raises(ValueError, match="non-empty subset"):
        pin_path.install(model, ())
    with pytest.raises(ValueError, match=r"layers \[0\] have no qkv Linear"):
        pin_path.install(model, ("qkv",))
    assert type(model.layers[0].self_attn.qkv_proj) is torch.nn.Identity


# ------------------------------------------------------------------------------------------ GPU
def _inputs(site: str, rows: int, seed: int, kind: str):
    out_features, in_features = pin_path.SHAPES[site]
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = (torch.randn(out_features, in_features, generator=g, device=DEV) * 0.02).to(torch.bfloat16)
    x = torch.randn(rows, in_features, generator=g, device=DEV)
    if kind == "heavy":
        # Heavy tails, a few massive channels and every 10th row zero (graph padding rows).
        x = x * torch.exp2(torch.randint(-6, 7, x.shape, generator=g, device=DEV).float())
        x[:, :6] *= 80.0
        x[9::10] = 0.0
    elif kind == "large":
        x = x * 64.0
    return x.to(torch.bfloat16).contiguous(), w.contiguous()


@pytest.fixture(scope="module")
def pins():
    return {site: pin_path.PinnedDenseGemm(site) for site in SITES}


@needs_sm107
@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("kind", ("normal", "heavy", "large"))
def test_the_pin_writes_the_bits_of_f_linear(pins, site, kind):
    pin = pins[site]
    for rows in sorted(pin.rows):
        for seed in range(2):
            x, w = _inputs(site, rows, seed + 31 * rows, kind)
            want = F.linear(x, w)
            got = pin(x, w)
            torch.cuda.synchronize()
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (site, rows, seed)


@needs_sm107
@pytest.mark.parametrize("site", SITES)
def test_the_pin_replays_from_a_cuda_graph(pins, site):
    pin = pins[site]
    inputs = [_inputs(site, rows, 7 + rows, "heavy") for rows in sorted(pin.rows)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for x, w in inputs:
            pin(x, w)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [pin(x, w) for x, w in inputs]
    for x, w in inputs:  # new values in the captured buffers
        x.copy_(torch.randn_like(x, dtype=torch.float32).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    for (x, w), out in zip(inputs, outs):
        assert torch.equal(out.view(torch.int16), F.linear(x, w).view(torch.int16)), site


@needs_sm107
def test_install_reclasses_each_site_and_pins_only_the_calls_it_takes(pins):
    from tensorrt_llm._torch.modules.linear import Linear

    def linear(site):
        out_features, in_features = pin_path.SHAPES[site]
        module = Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
        module.weight.data = _inputs(site, 8, 5, "normal")[1]
        return module.to(DEV)

    model = types.SimpleNamespace(
        layers=[
            _layer(i, linear("qkv"), linear("o_proj"), linear("pool"), linear("unpool"))
            for i in range(2)
        ]
    )
    installed = pin_path.install(model, ("unpool", "qkv", "o_proj"))
    assert sorted(installed) == ["o_proj", "qkv", "unpool"]
    assert type(model.layers[0].feed_forward.pooler) is Linear
    for site in ("qkv", "o_proj", "unpool"):
        module = pin_path.site_module(model.layers[1], site)
        assert isinstance(module, pin_path.PinnedDenseLinear) and isinstance(module, Linear)
        pin = installed[site]
        pin._reported.clear()
        for rows in (520, 584, 600, 648, 744, 768):
            x = _inputs(site, rows, rows, "normal")[0]
            got = module(x)
            want = F.linear(x, module.weight)
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), (site, rows)
        assert pin._reported == {r for r in (520, 584, 600, 648, 744, 768) if r in pin.rows}
        # A non-contiguous input of a pinned row count keeps the built-in path.
        pin._reported.clear()
        rows = min(pin.rows)
        wide = torch.zeros(rows, 2 * pin.in_features, device=DEV, dtype=torch.bfloat16)
        got = module(wide[:, : pin.in_features])
        torch.cuda.synchronize()
        assert pin._reported == set() and got.shape == (rows, pin.out_features)
    # A second install keeps one mixin and points the modules at the new pins.
    again = pin_path.install(model, ("qkv",))
    module = model.layers[0].self_attn.qkv_proj
    assert module._dense_gemm_pin is again["qkv"]
    assert type(module).__mro__.count(pin_path.PinnedDenseLinear) == 1

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import GraphModule, Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

from tensorrt_llm._torch.compilation.backend import Backend
from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceStrategy
from tensorrt_llm._torch.pyexecutor.engine import model_setup
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _isolate_environ() -> Iterator[None]:
    """Undo os.environ mutations (e.g. DISABLE_LAMPORT_REDUCE_NORM_FUSION) made by Backend."""
    with patch.dict(os.environ, {}, clear=False):
        yield


def _make_mapping() -> Mapping:
    return Mapping(world_size=4, tp_size=4, pp_size=1, rank=0, gpus_per_node=4)


def _make_llm_args(allreduce_strategy: str = "AUTO") -> SimpleNamespace:
    return SimpleNamespace(allreduce_strategy=allreduce_strategy)


def _optimize_ar_norm_out_fp8_graph(backend: Backend, mapping: Mapping) -> GraphModule:
    with FakeTensorMode() as fake_mode:
        hidden = torch.empty((4, 16), dtype=torch.bfloat16)
        residual = torch.empty((4, 16), dtype=torch.bfloat16)
        gamma = torch.empty((16,), dtype=torch.bfloat16)
        scale = torch.empty((1,), dtype=torch.float32)
        workspace = torch.empty((1,), dtype=torch.int64)

        def forward(
            hidden: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            scale: torch.Tensor,
            workspace: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            norm_out, residual_out = torch.ops.trtllm.allreduce(
                hidden,
                residual,
                gamma,
                None,
                None,
                workspace,
                mapping.tp_group,
                int(AllReduceStrategy.AUTO),
                int(AllReduceFusionOp.RESIDUAL_RMS_NORM),
                1e-5,
                False,
            )
            quant_out, out_scale = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
                norm_out, scale
            )
            return norm_out, residual_out, quant_out, out_scale

        inputs = [hidden, residual, gamma, scale, workspace]
        graph_module = make_fx(forward, tracing_mode="real")(*inputs)
        FakeTensorProp(graph_module, mode=fake_mode).propagate(*inputs)
        return backend.optimize(graph_module, inputs)


def _allreduce_nodes(graph_module: GraphModule) -> list[Node]:
    return [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.trtllm.allreduce.default
    ]


def _assert_fused_out_fp8_quant(graph_module: GraphModule) -> None:
    ar_nodes = _allreduce_nodes(graph_module)
    assert len(ar_nodes) == 1
    assert ar_nodes[0].args[7] == int(AllReduceStrategy.AUTO)
    assert ar_nodes[0].args[8] == int(AllReduceFusionOp.RESIDUAL_RMS_NORM_OUT_QUANT_FP8)
    targets = {node.target for node in graph_module.graph.nodes if node.op == "call_function"}
    assert torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor.default not in targets
    assert torch.ops.trtllm.copy_to_userbuffers.default not in targets


def _assert_fused_ub_ar(graph_module: GraphModule) -> None:
    ar_nodes = _allreduce_nodes(graph_module)
    assert len(ar_nodes) == 1
    assert ar_nodes[0].args[7] == int(AllReduceStrategy.UB)
    assert ar_nodes[0].args[8] == int(AllReduceFusionOp.RESIDUAL_RMS_NORM)
    targets = {node.target for node in graph_module.graph.nodes if node.op == "call_function"}
    assert torch.ops.trtllm.copy_to_userbuffers.default in targets
    assert torch.ops.trtllm.userbuffers_allreduce_finalize.default in targets


def test_ub_mc_supported_binding_is_exposed() -> None:
    assert callable(model_setup.ub.ub_mc_supported)


def test_backend_does_not_probe_ub_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_if_called() -> bool:
        raise AssertionError("UserBuffers must not be queried when enable_userbuffers=False")

    monkeypatch.setattr(model_setup.ub, "ub_supported", _fail_if_called)
    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", _fail_if_called)
    monkeypatch.setattr(model_setup.ub, "ub_mc_supported", _fail_if_called, raising=False)

    mapping = _make_mapping()
    backend = Backend(enable_inductor=False, enable_userbuffers=False, mapping=mapping)
    _assert_fused_out_fp8_quant(_optimize_ar_norm_out_fp8_graph(backend, mapping))


def test_init_userbuffers_respects_ub_skipmc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"count": 0}

    def fake_initialize_userbuffers_manager(*args: Any) -> None:
        called["count"] += 1

    monkeypatch.setenv("UB_SKIPMC", "1")
    monkeypatch.setattr(model_setup, "mpi_disabled", lambda: False)
    monkeypatch.setattr(model_setup.ub, "ub_supported", lambda: True)
    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", lambda: False)
    monkeypatch.setattr(
        model_setup.ub,
        "initialize_userbuffers_manager",
        fake_initialize_userbuffers_manager,
    )

    mapping = _make_mapping()
    assert (
        model_setup._init_userbuffers(
            mapping,
            _make_llm_args(),
            hidden_size=2048,
            max_num_tokens=128,
        )
        is False
    )
    assert called["count"] == 0

    backend = Backend(enable_inductor=False, enable_userbuffers=True, mapping=mapping)
    assert not any(custom_pass.pass_name.startswith("ub_") for custom_pass in backend.custom_passes)

    def _fail_if_provisional() -> bool:
        raise AssertionError("Backend must finalize non-UB passes when UB_SKIPMC is set")

    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", _fail_if_provisional)
    monkeypatch.setattr(model_setup.ub, "ub_mc_supported", _fail_if_provisional, raising=False)
    _assert_fused_out_fp8_quant(_optimize_ar_norm_out_fp8_graph(backend, mapping))


@pytest.mark.parametrize("mc_ready", [True, False])
def test_init_userbuffers_tracks_multicast_readiness(
    monkeypatch: pytest.MonkeyPatch, mc_ready: bool
) -> None:
    state = {"initialized": False}

    def fake_initialize_userbuffers_manager(*args: Any) -> None:
        state["initialized"] = True

    monkeypatch.delenv("UB_SKIPMC", raising=False)
    monkeypatch.setattr(model_setup, "mpi_disabled", lambda: False)
    monkeypatch.setattr(model_setup.ub, "ub_supported", lambda: True)
    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(model_setup.ub, "ub_mc_supported", lambda: mc_ready, raising=False)
    monkeypatch.setattr(
        model_setup.ub,
        "initialize_userbuffers_manager",
        fake_initialize_userbuffers_manager,
    )

    mapping = _make_mapping()
    assert (
        model_setup._init_userbuffers(
            mapping,
            _make_llm_args(),
            hidden_size=2048,
            max_num_tokens=128,
        )
        is mc_ready
    )
    assert state["initialized"] is True

    backend = Backend(enable_inductor=False, enable_userbuffers=True, mapping=mapping)
    optimized = _optimize_ar_norm_out_fp8_graph(backend, mapping)
    if mc_ready:
        _assert_fused_ub_ar(optimized)
    else:
        _assert_fused_out_fp8_quant(optimized)


@pytest.mark.parametrize("mc_ready", [True, False])
def test_backend_late_init_commits_after_multicast_initializes(
    monkeypatch: pytest.MonkeyPatch, mc_ready: bool
) -> None:
    state = {"initialized": False, "mc_ready": False}

    monkeypatch.delenv("UB_SKIPMC", raising=False)
    monkeypatch.setattr(model_setup.ub, "ub_supported", lambda: True)
    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(
        model_setup.ub,
        "ub_mc_supported",
        lambda: state["initialized"] and state["mc_ready"],
        raising=False,
    )

    mapping = _make_mapping()
    backend = Backend(enable_inductor=False, enable_userbuffers=True, mapping=mapping)

    _assert_fused_out_fp8_quant(_optimize_ar_norm_out_fp8_graph(backend, mapping))

    state["initialized"] = True
    state["mc_ready"] = mc_ready

    optimized = _optimize_ar_norm_out_fp8_graph(backend, mapping)
    if mc_ready:
        _assert_fused_ub_ar(optimized)
    else:
        _assert_fused_out_fp8_quant(optimized)

    def _fail_after_commit() -> bool:
        raise AssertionError("UserBuffers must not be re-queried after commit")

    monkeypatch.setattr(model_setup.ub, "ub_is_initialized", _fail_after_commit)
    monkeypatch.setattr(model_setup.ub, "ub_mc_supported", _fail_after_commit, raising=False)

    committed = _optimize_ar_norm_out_fp8_graph(backend, mapping)
    if mc_ready:
        _assert_fused_ub_ar(committed)
    else:
        _assert_fused_out_fp8_quant(committed)

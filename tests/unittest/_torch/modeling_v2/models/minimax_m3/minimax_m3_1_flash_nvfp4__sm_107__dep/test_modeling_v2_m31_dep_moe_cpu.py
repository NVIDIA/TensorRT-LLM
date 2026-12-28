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
"""Exercise the DEP decoder and step lifetime without building attention or a CUDA communicator."""

import importlib.util
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import _features, _router_index
from tensorrt_llm._torch.modeling_v2.catalog.moe import megamoe_cutedsl_nvfp4 as catalog
from tensorrt_llm._torch.modeling_v2.models import minimax_m3
from tensorrt_llm._torch.models import modeling_minimaxm3 as m3
from tensorrt_llm._torch.modules.multi_stream_utils import with_multi_stream
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoeBuffers,
    MegaMoECuteDslWeightView,
    MegaMoeKernel,
    MegaMoeLaunchBucket,
    MegaMoeProblem,
    run_cutedsl_megamoe_nvfp4,
)
from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import validating  # noqa: E402

pytestmark = pytest.mark.cpu_only
HIDDEN = 128
CAP = 32


@pytest.fixture(scope="module")
def dep() -> Iterator[ModuleType]:
    """Import the real DEP model even when the wheel lacks the SM107 target."""
    target = Path(__file__).parent.name
    name = f"{minimax_m3.__name__}.{target}"
    try:
        package = importlib.import_module(name)
    except _router_index.NoTarget:
        # Only the package initializer requires the native target. Keep its Python modules.
        spec = importlib.util.find_spec(name)
        assert spec is not None
        package = importlib.util.module_from_spec(spec)
        package.native_ops = SimpleNamespace()
    else:
        importlib.import_module(f"{name}.modeling")
        yield package
        return

    with pytest.MonkeyPatch.context() as modules:
        modules.setitem(sys.modules, name, package)
        modules.setattr(minimax_m3, target, package, raising=False)
        before = set(sys.modules)
        try:
            with pytest.MonkeyPatch.context() as loading:
                # Skip the native step hooks and keep this target out of the V2 registries.
                loading.setenv("TRTLLM_M31_DISABLE_DEP_HOOKS", "1")
                loading.setattr(_router_index, "_V2_DISABLED_BY_DEFAULT", set())
                loading.setattr(_features, "_DECORATED_TARGETS", set())
                loading.setattr(_features.PrefillCudaGraph, "_declared", {})
                importlib.import_module(f"{name}.modeling")
            yield package
        finally:
            for module in sys.modules.keys() - before:
                if module.startswith(f"{name}."):
                    sys.modules.pop(module)


def _decoder(
    dep: ModuleType, monkeypatch: pytest.MonkeyPatch, *, ep_size: int = 4, cap: int = CAP
) -> m3.MiniMaxM3DecoderLayer:
    def reject(*args, **kwargs):
        pytest.fail("DEP must not instantiate a V1 MoE or its scheduler")

    moe = dep.moe
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    monkeypatch.delenv("TRTLLM_ENABLE_DUMMY_ALLREDUCE", raising=False)
    monkeypatch.delenv("TRTLLM_M31_DISABLE_MEGAMOE_LOCAL", raising=False)
    monkeypatch.delenv("TRTLLM_M31_DISABLE_MEGAMOE_LOCAL_ROUTEQ", raising=False)
    monkeypatch.setattr(m3, "create_moe", reject)
    monkeypatch.setattr(m3, "MiniMaxM3MoE", reject)
    monkeypatch.setattr(m3, "MiniMaxM3Attention", lambda **kwargs: torch.nn.Identity())
    monkeypatch.setattr(m3.MiniMaxM3Gate, "forward", lambda self, x: torch.zeros(len(x), 8))
    monkeypatch.setattr(moe, "get_env_enable_pdl", lambda: False)
    monkeypatch.setattr(
        moe, "AutoTuner", SimpleNamespace(get=lambda: SimpleNamespace(is_tuning_mode=False))
    )
    # The CPU launch uses no CuTe views, and their setters require the optional DSL.
    for name in ("set_active_megamoe_cute_weight_cache", "set_active_megamoe_cute_buffer_cache"):
        monkeypatch.setattr(op, name, lambda cache: None, raising=False)
    cfg = SimpleNamespace(
        mapping=SimpleNamespace(
            moe_ep_size=ep_size, moe_ep_rank=0, tp_size=ep_size, enable_attention_dp=True
        ),
        max_num_tokens=max(128, 2 * cap),
        moe_max_num_tokens=cap,
        pretrained_config=SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=HIDDEN,
            intermediate_size=128,
            num_local_experts=8,
            num_experts_per_tok=2,
            rms_norm_eps=1e-6,
            torch_dtype=torch.bfloat16,
        ),
    )
    with monkeypatch.context() as construction:
        construction.setattr(torch.cuda, "Event", lambda: None)
        return m3.MiniMaxM3DecoderLayer(
            cfg,
            1,
            {m3.AuxStreamType.Attention: None, m3.AuxStreamType.MoeShared: None},
            moe_factory=dep.modeling.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep._moe_factory,
        )


def _bucket(
    problem: MegaMoeProblem,
    cap: int,
    launch: Callable[[MegaMoeKernel, MegaMoeBuffers, MegaMoECuteDslWeightView, int, bool], None],
) -> MegaMoeLaunchBucket:
    buffers = MegaMoeBuffers(
        activation=torch.empty(cap, HIDDEN // 2, dtype=torch.uint8),
        activation_sf=torch.empty(cap, HIDDEN // 16, dtype=torch.uint8),
        topk_idx_local=torch.empty(cap, 2, dtype=torch.int32),
        topk_weights=torch.zeros(cap, 2),
        combine_output=torch.empty(cap, 1, HIDDEN, dtype=torch.bfloat16),
        shared_workspace=torch.empty(0, dtype=torch.uint8),
        peer_offsets=tuple(range(problem.world_size)),
    )
    kernel = MegaMoeKernel(problem, cap, False, op.MegaMoeKernelProperties(0, False, False), launch)
    return MegaMoeLaunchBucket(kernel, buffers, {}, None)


def test_ep8_shared_expert_placement_in_forward(
    dep: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run the actual fork, stage and join with CPU callbacks in place of CUDA work.
    moe, se_side, weights = dep.moe, dep.se_side, dep.weights
    stream = "main"
    calls: list[str] = []
    recorded: list[str] = []
    lora = {}

    def record() -> None:
        recorded[:] = calls

    def join() -> None:
        assert recorded == calls, "The main stream must wait for the last auxiliary write"
        calls.append("join")

    @contextmanager
    def use_stream(name: str) -> Iterator[None]:
        nonlocal stream
        stream = name
        try:
            yield
        finally:
            stream = "main"

    class Shared(torch.nn.Module):
        def forward(self, x: torch.Tensor, *, lora_params: dict | None) -> torch.Tensor:
            assert lora_params is lora
            assert se_side.on_side() == (stream == "green")
            pinned = moe._linear._MXFP8_CUTE_DSL_DISPATCH_ACTIVE.get()
            calls.append(f"{stream}-pinned" if pinned else stream)
            return x * 2

    def gate(x: torch.Tensor) -> torch.Tensor:
        calls.append(f"gate-{stream}")
        return torch.zeros(len(x), 8)

    def stage(
        x: torch.Tensor,
        logits: torch.Tensor,
        bias: torch.Tensor,
        scale: torch.Tensor,
        factor: float,
        bufs: MegaMoeBuffers,
        *args: object,
    ) -> None:
        calls.append(f"stage-{stream}")
        bufs.activation[: len(x)].copy_(x[:, :1])

    def launch(
        kernel: MegaMoeKernel,
        inputs: MegaMoeBuffers,
        planes: MegaMoECuteDslWeightView,
        rows: int,
        deferred: bool,
    ) -> None:
        assert stream == "main"
        calls.append(f"launch-{kernel.capacity}")
        inputs.combine_output[:rows].copy_(inputs.activation[:rows, None, :1]).add_(1)

    layer = _decoder(dep, monkeypatch, ep_size=8, cap=256).block_sparse_moe
    assert isinstance(layer, moe.DepMoE)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(layer.gate, "forward", gate)
    monkeypatch.setattr(moe, "route_quant", stage)
    workspace = Mock()
    workspace.select_bucket.side_effect = lambda n: _bucket(
        layer.problem, layer._select_launch_max_tokens(n), launch
    )
    monkeypatch.setattr(moe, "SymmWorkspace", Mock(return_value=workspace))
    layer.bind(weights.ExpertWeights(weights.MoEWeightsSpec(HIDDEN, 128, 1), 0, 8, (1,)))
    layer.local = layer._prestage = layer._route_quant = True
    layer.shared_experts = Shared()
    layer.dummy_all_reduce = Mock(side_effect=lambda x: calls.append(f"fence-{stream}"))
    ready = Mock()
    ready.record.side_effect = record
    ready.wait.side_effect = join
    layer.events = (Mock(), ready)
    monkeypatch.setattr(layer, "aux_stream", "aux")
    monkeypatch.setattr(layer, "_dep_se_side_stream", "green", raising=False)
    layer._lever_environ = {}
    layer.default_shared_corun_band(se_side.CORUN_BAND)

    def check(rows: int, peer_rows: int, expected: list[str]) -> None:
        calls.clear()
        recorded.clear()
        metadata = SimpleNamespace(all_rank_num_tokens=[rows, peer_rows] + [0] * 6)
        x = torch.arange(rows, dtype=torch.bfloat16)[:, None].expand(-1, HIDDEN).contiguous()
        out = layer(x, metadata, lora_params=lora)
        assert calls == expected
        torch.testing.assert_close(out, x * 2 + (x + 1))
        assert not se_side.on_side() and not moe._linear._MXFP8_CUTE_DSL_DISPATCH_ACTIVE.get()

    def chunk(cap: int) -> list[str]:
        return ["stage-main", "fence-main", f"launch-{cap}", "fence-main"]

    with with_multi_stream(True):
        check(100, 100, ["gate-main", *chunk(128), "green", "join"])
        check(32, 100, ["gate-main", *chunk(128), "main"])
        check(64, 64, ["gate-main", *chunk(64), "aux-pinned", "join"])
        check(
            32,
            32,
            ["main", "gate-aux", "stage-aux", "join", "fence-main", "launch-32", "fence-main"],
        )
        check(0, 32, ["main", "join", "fence-main", "launch-32", "fence-main"])
        # A peer forces two 192-row launches, although the split estimate is only 128 rows.
        check(100, 384, ["gate-main", *chunk(192), *chunk(192), "main"])


@pytest.mark.parametrize("compiled", [False, True])
def test_decoder_binds_only_resident_weights_and_consumes_each_chunk(
    dep: ModuleType, monkeypatch: pytest.MonkeyPatch, compiled: bool
) -> None:
    moe, weights = dep.moe, dep.weights
    pending = []

    def run_core(**kwargs) -> torch.Tensor:
        assert not pending, "The model wrote the bucket before calling the shared core"
        return run_cutedsl_megamoe_nvfp4(**kwargs)

    def launch(kernel, inputs, planes, rows, deferred):
        assert planes.fc2_alpha is bank["1_fc2_alpha"]
        if rows:
            data, mask = pending.pop()
            assert rows == len(data)
            assert (inputs.activation[:rows] == data[:, :1]).all()
            assert (inputs.activation_sf[:rows] == data[:, :1] + 100).all()
            ids = torch.tensor([0, 1], dtype=torch.int32).repeat(rows, 1)
            scores = torch.tensor([0.25, 0.75]).repeat(rows, 1)
            if mask is not None:
                ids[mask.bool()] = -1
                scores[mask.bool()] = 0
            torch.testing.assert_close(inputs.topk_idx_local[:rows], ids)
            torch.testing.assert_close(inputs.topk_weights[:rows], scores)
        assert (inputs.topk_idx_local[rows:] == -1).all()
        assert (inputs.topk_weights[rows:] == 0).all()
        # Output aliases a reused symmetric buffer. Its contents must be consumed
        # before the next launch, even when two consecutive chunks share a bucket.
        inputs.combine_output[:rows].copy_(inputs.activation[:rows, None, :1]).add_(1)
        inputs.combine_output[:rows].masked_fill_(inputs.topk_idx_local[:rows, None, :1] < 0, 0)

    def stage(x, logits, bias, scale, factor, bufs, mask, *args):
        assert scale is layer._input_scale
        pending.append((x, mask))
        bufs.activation[: len(x)].copy_(x[:, :1])
        bufs.activation_sf[: len(x)].copy_(x[:, :1] + 100)
        bufs.topk_idx_local.fill_(-1)[: len(x)].copy_(torch.tensor([0, 1]))
        bufs.topk_weights.zero_()[: len(x)].copy_(torch.tensor([0.25, 0.75]))
        if mask is not None:
            bufs.topk_idx_local[: len(x)][mask.bool()] = -1
            bufs.topk_weights[: len(x)][mask.bool()] = 0

    class Workspace:
        def __init__(self, mapping, *, problem, **kwargs):
            self.bucket = _bucket(problem, CAP, launch)

        def select_bucket(self, rows):
            assert rows <= CAP
            return self.bucket

        def close(self):
            self.bucket = None

    monkeypatch.setattr(catalog, "run_cutedsl_megamoe_nvfp4", run_core)
    monkeypatch.setattr(moe, "SymmWorkspace", Workspace)
    monkeypatch.setattr(moe, "route_quant", stage)
    decoder = _decoder(dep, monkeypatch)
    layer = decoder.block_sparse_moe
    assert isinstance(layer, moe.DepMoE)
    assert layer.problem.combine_format == "bf16"
    assert not any("experts." in key for key in decoder.state_dict())
    bank = weights.ExpertWeights(weights.MoEWeightsSpec(HIDDEN, 128, 2), 0, 4, (0, 1))
    x = torch.arange(1, 66, dtype=torch.bfloat16)[:, None].expand(-1, HIDDEN).contiguous()
    metadata = SimpleNamespace(all_rank_num_tokens=[65, 0, 1, 9])
    with pytest.raises(RuntimeError, match="bound expert"):
        layer(x, metadata)
    layer.bind(bank)
    first = layer.workspace
    assert isinstance(first, Workspace)
    bank.load_state_dict(bank.state_dict(), assign=True)
    layer.bind(bank)
    assert first.bucket is None
    expected = x + 1
    run = torch.compile(layer, fullgraph=True, backend="aot_eager") if compiled else layer
    with validating(moe.megamoe_cutedsl_nvfp4):
        assert torch.equal(run(x, metadata), expected)
        state = layer.padding = dep.pad_mask.PadMask()
        state.mask = torch.tensor([1, 0], dtype=torch.uint8)
        metadata.all_rank_num_tokens = [2, 0, 0, 1]
        masked = torch.stack([torch.zeros_like(x[0]), expected[1]])
        first_output = run(x[:2], metadata)
        assert torch.equal(first_output, masked)
        state.end()
        assert torch.equal(run(x[:2], metadata), expected[:2])
        if compiled:
            assert torch.equal(first_output, masked)
            metadata.all_rank_num_tokens = [0, 65, 1, 9]
            assert run(x[:0], metadata).shape == (0, HIDDEN)


def test_forward_discards_mask_when_routing_fails(
    dep: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = dep.modeling.ModelingV2MiniMaxM31FlashNvfp4Sm107Dep
    model = target.__new__(target)
    torch.nn.Module.__init__(model)
    model._pad_layers = 1
    model._pad_mask = dep.pad_mask.PadMask()

    def fail(self, *args, **kwargs):
        assert self._pad_mask.mask.tolist() == [1, 0]
        raise RuntimeError("route failed")

    monkeypatch.setattr(m3.MiniMaxM3VLForConditionalGeneration, "forward", fail)
    metadata = SimpleNamespace(num_contexts=0, num_seqs=2, all_rank_num_tokens=[2] * 4)
    spec = SimpleNamespace(dummy_slot_row=8, batch_slot_ids=torch.tensor([8, 2]))
    with pytest.raises(RuntimeError, match="route failed"):
        model(metadata, input_ids=torch.arange(2), spec_metadata=spec)
    assert model._pad_mask.mask is None
    assert model._pad_mask.requests is None

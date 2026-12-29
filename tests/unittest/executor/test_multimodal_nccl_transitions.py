# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU NCCL ordering contracts for multimodal block graphs and eager tails."""

from __future__ import annotations
import __future__

import ast
import contextlib
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_only
_MODELS = Path(__file__).resolve().parents[3] / "tensorrt_llm/_torch/models"


def _load_methods(file: str, name: str, methods: set[str], namespace: dict[str, Any]) -> type:
    source = _MODELS / file
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    node.bases = []
    node.keywords = []
    node.decorator_list = []
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace[name]


def _runner(*, world_size: int, sync: bool, capturing: bool = False) -> SimpleNamespace:
    state = SimpleNamespace(events=[], policy_queries=0)

    class Stream:
        def synchronize(self) -> None:
            assert not capturing
            state.events.append("wait")

    class Graph:
        def replay(self) -> None:
            state.events.append("graph")

    def policy() -> bool:
        state.policy_queries += 1
        return sync

    namespace: dict[str, Any] = {
        "torch": SimpleNamespace(
            inference_mode=contextlib.nullcontext,
            ops=SimpleNamespace(trtllm=SimpleNamespace(nccl_graph_transition_sync_enabled=policy)),
            cuda=SimpleNamespace(
                current_stream=Stream, is_current_stream_capturing=lambda: capturing
            ),
        ),
        "EncoderGraphKey": namedtuple("EncoderGraphKey", "total_tokens num_contexts"),
    }
    cls = _load_methods(
        "multimodal_encoder_graph.py",
        "MultimodalEncoderGraphRunner",
        {"__init__", "maybe_run", "_replay"},
        namespace,
    )
    cls._log_cuda_graph_memory_warning = lambda _: None
    runner = cls(
        encoder_fn=None,
        metadata_provider=SimpleNamespace(refresh_in_place=lambda *_: None),
        config=SimpleNamespace(buckets=[(16, 1)], enable_replay_stats=False),
        io_adapter=SimpleNamespace(
            copy_inputs=lambda *_: None, collect_outputs=lambda outputs, _: outputs
        ),
        world_size=world_size,
    )
    runner._select_bucket = lambda *_: "key"
    runner._padded_seq_lengths = lambda lengths, **_: lengths
    runner._padded_key_for_bucket = lambda _: "key"
    runner._assert_metadata_buffers_stable = lambda *_: None
    runner._captured = {
        "key": SimpleNamespace(
            graph=Graph(),
            inputs={},
            metadata=None,
            metadata_tensor_ptrs={},
            outputs={"x": object()},
        )
    }
    state.runner = runner
    state.submit = lambda: runner.maybe_run(seq_lengths=[16], inputs={})
    return state


@pytest.mark.parametrize("world_size", [1, 2], ids=["local-encoder", "tp-encoder"])
@pytest.mark.parametrize("sync", [False, True], ids=["auto", "sync"])
def test_multimodal_replay_brackets_eager_tail(world_size: int, sync: bool) -> None:
    state = _runner(world_size=world_size, sync=sync)
    for _ in range(2):
        assert state.submit() is not None
        state.events.append("eager-tail")
    replay = ["wait", "graph", "wait"] if world_size > 1 and sync else ["graph"]
    assert state.events == (replay + ["eager-tail"]) * 2
    assert state.policy_queries == (1 if world_size > 1 else 0)


def test_multimodal_nested_capture_does_not_host_wait() -> None:
    state = _runner(world_size=2, sync=True, capturing=True)
    state.submit()
    assert state.events == ["graph"]


@pytest.mark.parametrize("missing", ["bucket", "capture"])
def test_multimodal_graph_miss_stays_eager(missing: str) -> None:
    state = _runner(world_size=2, sync=True)
    if missing == "bucket":
        state.runner._select_bucket = lambda *_: None
    else:
        state.runner._captured.clear()
    assert state.submit() is None
    assert state.events == []


@pytest.mark.parametrize(
    ("file", "name"),
    [
        ("modeling_glm5_next_vision.py", "Glm5NextVisionModel"),
        ("modeling_qwen3vl.py", "Qwen3VisionModel"),
    ],
)
@pytest.mark.parametrize("attention_dp", [False, True])
def test_vision_factory_passes_effective_tp_size(file: str, name: str, attention_dp: bool) -> None:
    namespace = {
        "torch": SimpleNamespace(float32="fp32", int32="int32"),
        "MultimodalEncoderGraphRunner": lambda **kwargs: kwargs,
        "EncoderGraphTensorSpec": lambda **kwargs: kwargs,
        "_Glm5NextVisionGraphMetadataProvider": lambda _: None,
        "_Qwen3VisionEncoderMetadataProvider": lambda _: None,
    }
    cls = _load_methods(file, name, {"_build_blocks_graph_runner"}, namespace)
    model = cls()
    model._encoder_graph_fn = lambda *_: None
    model.model_config = SimpleNamespace(
        mapping=SimpleNamespace(tp_size=2, enable_attention_dp=attention_dp)
    )
    model.config = SimpleNamespace(hidden_size=8)
    model.head_dim = 4
    model.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=SimpleNamespace(dtype="bf16")))
    model.rotary_pos_emb = SimpleNamespace(rotary_cos_sin=SimpleNamespace(shape=(4,), dtype="fp32"))
    model.deepstack_visual_indexes = []
    result = model._build_blocks_graph_runner(object())
    assert result["world_size"] == (1 if attention_dp else 2)

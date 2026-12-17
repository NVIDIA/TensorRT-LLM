# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Inkling 2 target's engine glue: the step plan of a decode step, which a
captured CUDA graph replays, the pre-replay hook, and the config errors raised before any weight
is declared."""

import re
from types import SimpleNamespace

import pytest
import torch
from _inkling2_cpu_manager import cpu_manager, small_text_config, stub_pages

from tensorrt_llm._torch.modeling_v2.models.inkling2.config import InklingDims
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    modeling,
)

pytestmark = pytest.mark.cpu_only

_STEP_FIELDS = (
    "query_start",
    "kv_len",
    "token_request",
    "has_state",
    "conv_slots",
    "tile_request",
    "tile_start",
    "tau",
)
#: Three requests decode one token each; the third is a one-token prompt (no cached tokens), as
#: the engine puts a final one-token context into a decode graph.
_CACHED = [20, 5, 0]


def _decode_step(monkeypatch):
    """A CPU manager holding requests 0-2, its geometry, and the step's metadata as the engine
    gives it for a decode step (`num_contexts == 0`) and for the same rows planned as contexts."""
    manager = cpu_manager(monkeypatch, tokens_per_block=4, sliding_window_size=8)
    stub_pages(
        manager,
        sliding=[[-1, -1, -1, 3, 4, 5], [0, 1], [7]],
        full=[list(range(6)), [0, 1], [7]],
    )
    manager.prepare_resources(
        SimpleNamespace(all_requests=lambda: [SimpleNamespace(py_request_id=r) for r in range(3)])
    )
    dims = InklingDims.from_config(small_text_config(sliding_window_size=8))
    kv_lens = [c + 1 for c in _CACHED]

    def metadata(num_contexts):
        return SimpleNamespace(
            kv_cache_manager=manager,
            num_seqs=3,
            num_contexts=num_contexts,
            request_ids=[0, 1, 2],
            seq_lens=torch.tensor([1, 1, 1], dtype=torch.int32),
            kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=list(_CACHED)),
            # The engine's buffer holds more rows than the step's.
            kv_lens_cuda=torch.tensor(kv_lens + [0, 0], dtype=torch.int32),
        )

    return manager, SimpleNamespace(dims=dims), metadata


def test_a_decode_step_plans_on_the_device_what_the_host_would(monkeypatch):
    manager, core, metadata = _decode_step(monkeypatch)
    positions = torch.tensor([_CACHED], dtype=torch.int32)
    host = modeling.Inkling2SmallCore._plan(core, metadata(num_contexts=3), positions, 3)
    # The slots and tables are views of the step buffers. Keep the host plan's rows, then empty the
    # buffers, so the decode plan passes only if it stages the rows again.
    expected = {field: getattr(host, field).clone() for field in _STEP_FIELDS}
    host_tables = {layer: t.clone() for layer, t in host.page_tables.items()}
    manager.step_slots.fill_(-1)
    manager.step_tables.fill_(-1)
    decode = modeling.Inkling2SmallCore._plan(core, metadata(num_contexts=0), positions, 3)
    for field in _STEP_FIELDS:
        assert torch.equal(getattr(decode, field), expected[field]), field
    assert decode.block_t == host.block_t
    assert decode.has_state.tolist() == [1, 1, 0]
    for layer, table in decode.page_tables.items():
        assert torch.equal(table, host_tables[layer]), layer
        # The tables keep the buffer's row stride, so a captured graph's launches stay valid.
        assert table.stride(0) == manager.step_tables.shape[-1]


def test_a_captured_decode_step_reads_the_buffers_without_staging(monkeypatch):
    manager, core, metadata = _decode_step(monkeypatch)
    monkeypatch.setattr(modeling, "capturing", lambda: True)

    def no_host_work(*args, **kwargs):
        raise AssertionError("a captured step staged its rows")

    manager.stage_step = no_host_work
    positions = torch.tensor([_CACHED], dtype=torch.int32)
    step = modeling.Inkling2SmallCore._plan(core, metadata(num_contexts=0), positions, 3)
    assert step.conv_slots.data_ptr() == manager.step_slots.data_ptr()


def test_the_pre_replay_hook_stages_the_step_in_place(monkeypatch):
    manager, _, metadata = _decode_step(monkeypatch)
    hooks = []
    modeling.ModelingV2Inkling2SmallNvfp4Sm103Tep4.register_cuda_graph_pre_replay_hooks(
        None, SimpleNamespace(register_pre_replay_hook=hooks.append)
    )
    (hook,) = hooks
    slots_ptr, tables_ptr = manager.step_slots.data_ptr(), manager.step_tables.data_ptr()
    hook(key=None, num_tokens=3, static_tensors={}, current_inputs={"attn_metadata": metadata(0)})
    assert manager.step_slots.data_ptr() == slots_ptr
    assert manager.step_tables.data_ptr() == tables_ptr
    assert manager.step_slots[:3].tolist() == manager._conv_slots.lookup([0, 1, 2])
    assert manager.step_tables[0, 0, :6].tolist() == [-1, -1, -1, 3, 4, 5]


def test_the_model_names_the_quant_config_it_could_not_find(tmp_path):
    config = SimpleNamespace(
        text_config=SimpleNamespace(), _name_or_path=str(tmp_path), torch_dtype=torch.bfloat16
    )
    with pytest.raises(ValueError, match=re.escape(f"no hf_quant_config.json in '{tmp_path}'")):
        modeling.Inkling2SmallCore(SimpleNamespace(pretrained_config=config))


def test_the_model_refuses_a_config_without_a_dtype():
    config = SimpleNamespace(text_config=SimpleNamespace(), torch_dtype=None)
    with pytest.raises(ValueError, match="declares no dtype"):
        modeling.ModelingV2Inkling2SmallNvfp4Sm103Tep4(SimpleNamespace(pretrained_config=config))

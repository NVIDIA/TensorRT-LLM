# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp16_moetp4ep4 target's step wiring (host-side, no GPU): the KDA verify's dense output, the one path the text
model runs for a step, and the DSpark worker reading the current batch-to-slot buffer. The family's
``test_kimi_k3_step.py`` and ``test_kimi_k3_attn_res.py`` check how a step is classified."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    KDAIntermediateLayerCache,
    KDAReplayLayerCache,
)

__extra_import_path__ = [".."]
from _kimi_k3_decode_step import (  # noqa: E402
    SLOT_ORDERS,
    STEP_PATHS,
    check_drafter_inputs_use_current_slot_buffer,
    check_each_step_takes_one_path_through_every_layer,
    check_spec_accept_uses_current_slot_buffer,
)

try:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_100__tp16_moetp4ep4 import (  # noqa: E501
        kda as target_kda,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_100__tp16_moetp4ep4 import (  # noqa: E501
        modeling as target,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_100__tp16_moetp4ep4 import (  # noqa: E501
        spec_worker,
    )
except NoTarget as no_target:
    pytest.skip(str(no_target), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def _kda_verify_module(monkeypatch, seen):
    """A K3DecodeKDA shell whose three verify paths record their call and store a known core."""
    module = object.__new__(target_kda.K3DecodeKDA)
    torch.nn.Module.__init__(module)
    module.num_heads = 2
    module.head_dim = 128
    module.layer_idx = 0
    module._decode_weights_built = True
    module.k3_buffers = object()
    core = torch.arange(8 * 2 * 128, dtype=torch.float32).to(torch.bfloat16).reshape(8, 2, 128)

    def k3_verify(x, num_steps, layer_cache, ssm_pool, slots, replay_slots):
        seen.append(("_k3_verify", slots.item(), replay_slots.item()))
        return core.reshape(8, -1)

    def path(name):
        def run(x, num_steps, layer_cache, slots, output, replay_slots=None):
            seen.append(name)
            return module._store_core(core.reshape(8, -1), output)

        return run

    monkeypatch.setattr(module, "_k3_verify", k3_verify)
    monkeypatch.setattr(module, "_verify_replay", path("_verify_replay"))
    monkeypatch.setattr(module, "_verify_sequential", path("_verify_sequential"))
    return module, core


def _verify_cache(kind):
    empty = torch.empty(0)
    if kind == "records":
        return KDAReplayLayerCache(
            conv=empty, temporal=empty, kda_conv_q=empty, kda_state_tok=torch.empty(1)
        )
    if kind == "replay":
        return KDAReplayLayerCache(conv=empty, temporal=empty, kda_conv_q=empty)
    return KDAIntermediateLayerCache(conv=empty, temporal=empty)


@pytest.mark.parametrize("use_output_buffer", [False, True])
@pytest.mark.parametrize(
    "kind,replay_slot,expected_call",
    [
        ("records", None, ("_k3_verify", 0, 0)),
        ("records", 3, ("_k3_verify", 0, 3)),
        ("replay", None, "_verify_replay"),  # the replay caches alone: kda_mtp_decode
        ("sequential", None, "_verify_sequential"),  # FLA token by token
    ],
)
def test_kda_verify_takes_the_path_of_the_managers_state(
    monkeypatch, kind, replay_slot, expected_call, use_output_buffer
):
    """The KDA verify path follows the manager's speculative state, and every path returns the dense core
    [N T, H, 128], in the breakable CUDA graph's buffer when one is given."""
    seen = []
    module, core = _kda_verify_module(monkeypatch, seen)
    output = torch.empty_like(core) if use_output_buffer else None
    slots = torch.tensor([0], dtype=torch.int32)
    replay_slots = None if replay_slot is None else torch.tensor([replay_slot], dtype=torch.int32)
    result = module._verify(torch.empty(8, 16), 8, _verify_cache(kind), slots, output, replay_slots)
    assert seen == [expected_call]
    torch.testing.assert_close(result, core, rtol=0, atol=0)
    if output is not None:
        assert result is output


def test_kda_verify_records_need_the_decode_kernels(monkeypatch):
    """A manager keeping the per-draft records, which only the K3 kernels write, with a layer whose decode weights
    are not built: refused, not run on another path."""
    seen = []
    module, _ = _kda_verify_module(monkeypatch, seen)
    module._decode_weights_built = False
    with pytest.raises(AssertionError, match="per-token verify states"):
        module._verify(
            torch.empty(8, 16),
            8,
            _verify_cache("records"),
            torch.tensor([0], dtype=torch.int32),
            None,
        )
    assert seen == []


@pytest.mark.parametrize("seq_lens,num_contexts,rows,path", STEP_PATHS)
def test_each_step_takes_one_path_through_every_layer(seq_lens, num_contexts, rows, path):
    check_each_step_takes_one_path_through_every_layer(target, seq_lens, num_contexts, rows, path)


@pytest.mark.parametrize("request_ids,expected", SLOT_ORDERS)
def test_spec_accept_uses_current_slot_buffer(monkeypatch, request_ids, expected):
    check_spec_accept_uses_current_slot_buffer(monkeypatch, spec_worker, request_ids, expected)


@pytest.mark.parametrize("num_contexts", [0, 1])
@pytest.mark.parametrize("paged", [False, True])
def test_drafter_inputs_use_current_slot_buffer(monkeypatch, num_contexts, paged):
    check_drafter_inputs_use_current_slot_buffer(monkeypatch, spec_worker, num_contexts, paged)


@pytest.mark.parametrize("num_tokens", [5, 8], ids=["padded", "exact"])
def test_core_break_zeroes_only_padding_rows(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    from _kda_graph_test_utils import KdaCoreStub, assert_kda_padding_rows

    metadata = SimpleNamespace(num_tokens=num_tokens)
    layer = KdaCoreStub()
    attrs = {"attention_metadata": lambda: metadata}
    monkeypatch.setattr(target_kda, "get_model_extra_attrs", lambda: attrs)
    monkeypatch.setitem(target_kda._BREAK_LAYERS, "0", layer)
    assert_kda_padding_rows(target_kda._core_inplace, num_tokens)

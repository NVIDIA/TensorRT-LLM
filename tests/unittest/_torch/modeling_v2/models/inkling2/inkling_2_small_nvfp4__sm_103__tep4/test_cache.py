# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the Inkling 2 KV cache manager: the decoder layers' recurrent twins and their
windows, the slots of windows the manager keeps and their share of the KV cache budget (snapshots
under block reuse included), the step buffers against the KV cache's retention, and the check that
a window kind's layers share their pages."""

import re
from types import SimpleNamespace

import pytest
import torch
from _inkling2_cpu_manager import cpu_manager, give_slots, small_text_config, stub_pages

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind, RoleLayout
from tensorrt_llm._torch.modeling_v2.models.inkling2.config import InklingDims
from tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4 import (
    cache,
)
from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import (
    DISABLE_ENV,
    DISAGG_GEN_PREFETCH_REQUESTS_ENV,
    PRIORITIZE_FIRST_TOKEN_ENV,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _compute_index_mapper_capacity,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.page_table import (
    ByHead,
    PageTableSpec,
    Replicated,
    Sectioned,
)
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import LayerId

pytestmark = pytest.mark.cpu_only

#: The managers below slide layer 0 over 8 tokens; layer 1 is global; 4 tokens per block.
_WINDOW = 8
_TOKENS_PER_BLOCK = 4
_TP4 = Mapping(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4)
_OVERLAP_OFF = dict(disable_overlap_scheduler=True)


@pytest.mark.parametrize(
    "num_layers, layer_mask", [(1, None), (2, [True, False])], ids=["fewer_layers", "a_layer_mask"]
)
def test_the_manager_keeps_the_models_own_layers(monkeypatch, num_layers, layer_mask):
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, *a, **kw: None)
    with pytest.raises(ValueError, match="keeps the 2 decoder layers of the model"):
        cache.Inkling2KVCacheManager(
            KvCacheConfig(enable_block_reuse=False),
            "SELF",
            num_layers=num_layers,
            num_kv_heads=4,
            layer_mask=layer_mask,
            pretrained_config=SimpleNamespace(text_config=small_text_config()),
            mapping=_TP4,
        )


@pytest.mark.parametrize("num_kv_heads", [4, [4, 4]], ids=["one_count", "per_layer"])
def test_every_decoder_layer_gets_a_recurrent_twin_after_the_decoder_layers(
    monkeypatch, num_kv_heads
):
    manager = cpu_manager(monkeypatch, mapping=_TP4, num_kv_heads=num_kv_heads)
    args, kwargs = manager.base_args
    # The base manager takes keywords only, and derives its layers from the masks.
    assert args == () and "num_layers" not in kwargs and "layer_mask" not in kwargs
    params = kwargs["mamba_params"]
    assert params.mamba_layer_mask == [False, False, True, True]
    assert params.target_full_attention_layer_mask == [True, True, False, False]
    assert params.num_mamba_layers == 2 and params.num_draft_layers == 0
    # A twin keeps no attention pages.
    assert kwargs["num_kv_heads"] == (4 if isinstance(num_kv_heads, int) else [4, 4, 0, 0])
    # The geometry the base manager checks splits evenly over the 4 ranks.
    assert params.num_heads % 4 == 0 and params.n_groups % 4 == 0


def test_a_twin_keeps_a_window_of_each_stream_for_this_ranks_channels(monkeypatch):
    manager = cpu_manager(monkeypatch, mapping=_TP4)
    # 4 KV heads of 16 split over 4 ranks; the attention and MoE outputs are 64 wide on every one.
    widths = {"k": 16, "v": 16, "attn": 64, "mlp": 64}
    buffers = manager._get_recurrent_buffer_configs(3)
    assert [buffer.role for buffer in buffers] == [cache.CONV_ROLES[name] for name in widths]
    assert [buffer.size for buffer in buffers] == [3 * w * 2 for w in widths.values()]
    assert manager._state_anchor_role == cache.CONV_ROLES["k"]
    dims = InklingDims.from_config(small_text_config())
    assert cache.window_bytes_per_slot(dims, 4) == 2 * sum(b.size for b in buffers)


def test_a_disaggregated_transfer_moves_each_stream_with_its_sharding(monkeypatch):
    """The key and value windows split with the KV heads, row by row; the attention and MoE
    outputs' windows are the same on every rank. The attention pages keep the base manager's
    layout, and none of the SSM or convolution state `MambaHybridCacheManagerV2` lays out is
    stated: the twins keep none."""
    base_spec = PageTableSpec(role_layouts={"key": ByHead(), "value": ByHead()})
    monkeypatch.setattr(KVCacheManagerV2, "page_table_spec", lambda self: base_spec)
    manager = cpu_manager(monkeypatch, mapping=_TP4)
    manager._attention_cache_layout_policy = None

    # 4 KV heads of 16 over 4 ranks: a row of one rank's key window is 16 bf16 values.
    rows = Sectioned((32, 32, 32), dtype=torch.bfloat16)
    spec = manager.page_table_spec()
    assert dict(spec.role_layouts) == {
        "key": ByHead(),
        "value": ByHead(),
        cache.CONV_ROLES["k"]: rows,
        cache.CONV_ROLES["v"]: rows,
        cache.CONV_ROLES["attn"]: Replicated(),
        cache.CONV_ROLES["mlp"]: Replicated(),
    }
    for roles in (spec.untransferred_roles, spec.derived_roles, spec.request_rebuilt_roles):
        assert not roles & set(cache.CONV_ROLES.values())

    # The native transfer's hooks say the same.
    kinds = manager.get_disagg_role_mapper_kinds()
    assert {role: kinds[cache.CONV_ROLES[role]] for role in cache.CONV_ROLES} == {
        "k": MapperKind.SECTIONED,
        "v": MapperKind.SECTIONED,
        "attn": MapperKind.REPLICATED,
        "mlp": MapperKind.REPLICATED,
    }
    for role, kind in KVCacheManagerV2.get_disagg_role_mapper_kinds(manager).items():
        assert kinds[role] == kind, role
    layouts = manager.get_disagg_role_layouts()
    assert layouts == {
        cache.CONV_ROLES["k"]: RoleLayout(section_bytes=rows.section_bytes),
        cache.CONV_ROLES["v"]: RoleLayout(section_bytes=rows.section_bytes),
    }
    # The two windows share a pool (equal sizes) but not a view, whose sections are one window's.
    partitions = {
        name: manager.get_disagg_pool_view_partition(LayerId(2), cache.CONV_ROLES[name])
        for name in ("k", "v")
    }
    assert partitions["k"] != partitions["v"]


#: Deployments of 23 requests a step: the engine's keywords, the mapping, and the requests that
#: hold a KV cache at once, as batches of `max_batch_size` and requests beyond them.
_RESIDENTS = [
    pytest.param(dict(disable_overlap_scheduler=True), _TP4, 1, 0, id="overlap_off"),
    # A request that retires keeps its cache while the request that replaces it starts.
    pytest.param(dict(disable_overlap_scheduler=False), _TP4, 2, 0, id="overlap_on"),
    pytest.param({}, _TP4, 2, 0, id="no_keywords_is_overlap_on"),
    pytest.param(
        dict(disable_overlap_scheduler=True, gen_preemption_headroom=9),
        _TP4,
        1,
        9,
        id="overlap_off_gen_preemption_headroom",
    ),
    pytest.param(
        dict(disable_overlap_scheduler=False, gen_preemption_headroom=9),
        _TP4,
        2,
        9,
        id="overlap_on_gen_preemption_headroom",
    ),
    pytest.param(dict(disable_overlap_scheduler=True, is_disagg=True), _TP4, 2, 0, id="disagg"),
    pytest.param(
        dict(disable_overlap_scheduler=True),
        Mapping(world_size=1, tp_size=1, rank=0),
        1,
        0,
        id="tp1_overlap_off",
    ),
]


@pytest.fixture
def no_prefetch(monkeypatch):
    """A generation server prefetches no request, whatever a model loaded earlier asked for."""
    monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "0")


@pytest.mark.parametrize("deployment, mapping, batches, beyond", _RESIDENTS)
def test_the_manager_keeps_a_slot_for_every_sequence_the_index_pool_admits(
    monkeypatch, no_prefetch, deployment, mapping, batches, beyond
):
    """The base manager sizes the slot pool, its floor and its quota from
    `_max_resident_sequences`. The count is the one `KVCacheManagerV2` sizes its index pool from."""
    manager = cpu_manager(monkeypatch, max_batch_size=23, mapping=mapping, deployment=deployment)
    assert manager._max_resident_sequences() == batches * 23 + beyond
    admitted, _ = _compute_index_mapper_capacity(
        23,
        mapping,
        is_disagg=manager.is_disagg,
        disable_overlap_scheduler=manager._disable_overlap_scheduler,
        num_reserved_index_slots=0,
        has_guard_page=False,
        gen_preemption_headroom=manager.gen_preemption_headroom,
    )
    assert manager._max_resident_sequences() == admitted
    # The base manager lowers `max_batch_size` while it searches for the largest one a quota holds.
    manager.max_batch_size = 5
    assert manager._max_resident_sequences() == batches * 5 + beyond


def test_a_generation_server_keeps_slots_for_the_requests_it_prefetches(monkeypatch):
    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv(PRIORITIZE_FIRST_TOKEN_ENV, raising=False)
    monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "3")
    manager = cpu_manager(
        monkeypatch,
        max_batch_size=23,
        mapping=_TP4,
        deployment=dict(is_disagg=True, disable_overlap_scheduler=True),
    )
    assert manager._max_resident_sequences() == 2 * 23 + 3


@pytest.mark.parametrize("deployment, mapping, batches, beyond", _RESIDENTS)
def test_the_windows_count_against_the_kv_cache_budget(
    monkeypatch, no_prefetch, deployment, mapping, batches, beyond
):
    """Every resident request and every reserved dummy slot (the CUDA-graph padding request's)
    holds windows: fixed bytes on top of the attention pages' cost. The estimate charges the
    residents the manager keeps slots for."""
    manager = cpu_manager(monkeypatch, max_batch_size=23, mapping=mapping, deployment=deployment)
    charged = _window_slots_charged(monkeypatch, mapping, deployment)
    assert charged == manager._max_resident_sequences() + 1 == batches * 23 + beyond + 1


def test_attention_dp_reserves_one_more_dummy_slot_of_windows(monkeypatch, no_prefetch):
    mapping = Mapping(world_size=4, tp_size=4, enable_attention_dp=True)
    charged = _window_slots_charged(monkeypatch, mapping, dict(disable_overlap_scheduler=True))
    assert charged == 23 + 1 + 1


@pytest.mark.parametrize(
    "deployment, residents, state_config, slots_per_resident, slope, partial_pages",
    [
        # A snapshot at each prompt's end: a second slot per resident request.
        (_OVERLAP_OFF, 23, MambaStateConfig(additional_snapshot_offsets_from_end=[0]), 2, 0, True),
        # The overlap scheduler doubles the residents, and so their snapshots and partial pages.
        (
            dict(disable_overlap_scheduler=False),
            2 * 23,
            MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
            2,
            0,
            True,
        ),
        # One every 256 tokens: their slots scale with the tokens.
        (_OVERLAP_OFF, 23, MambaStateConfig(periodic_snapshot_interval=256), 1, 1, True),
        # No snapshot points the policy places: what block reuse off costs.
        (_OVERLAP_OFF, 23, MambaStateConfig(), 1, 0, False),
    ],
    ids=["prompt_end", "prompt_end_overlap_on", "periodic", "no_policy"],
)
def test_snapshots_count_against_the_kv_cache_budget_under_block_reuse(
    monkeypatch,
    no_prefetch,
    deployment,
    residents,
    state_config,
    slots_per_resident,
    slope,
    partial_pages,
):
    """As the hybrid manager costs recurrent state: a slot per snapshot, and, once the policy
    places any, the partial attention page a snapshot keeps, once per resident request."""
    config = KvCacheConfig(enable_block_reuse=True, mamba_state_config=state_config)
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    per_slot = cache.window_bytes_per_slot(InklingDims.from_config(small_text_config()), 1)
    assert _cost(monkeypatch, mapping, config, **deployment) == (
        100 + slope * -(-per_slot // 256),
        7
        + (slots_per_resident * residents + 1) * per_slot
        + (residents * 100 * _TOKENS_PER_BLOCK if partial_pages else 0),
    )


def _window_slots_charged(monkeypatch, mapping, deployment) -> int:
    """The slots of windows the manager's cost adds to the attention pages' fixed bytes without
    block reuse."""
    slope, fixed = _cost(
        monkeypatch, mapping, KvCacheConfig(enable_block_reuse=False), **deployment
    )
    assert slope == 100
    per_slot = cache.window_bytes_per_slot(
        InklingDims.from_config(small_text_config()), mapping.tp_size
    )
    slots, rest = divmod(fixed - 7, per_slot)
    assert rest == 0
    return slots


def _cost(monkeypatch, mapping, kv_cache_config, **deployment):
    """The manager's cost over an attention cost of 100 bytes per token and 7 fixed, for 23
    requests a step, a 4096-token context and the keywords the engine passes."""
    monkeypatch.setattr(
        KVCacheManagerV2,
        "get_cache_size_per_token",
        classmethod(lambda cls, model_config, mapping, **kwargs: (100, 7)),
    )
    return cache.Inkling2KVCacheManager.get_cache_size_per_token(
        SimpleNamespace(pretrained_config=SimpleNamespace(text_config=small_text_config())),
        mapping,
        max_batch_size=23,
        kv_cache_config=kv_cache_config,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_seq_len=4096,
        spec_config=None,
        **deployment,
    )


@pytest.mark.parametrize(
    "avg_seq_len, max_seq_len, tokens",
    [(None, 4096, 2049), (None, 1000, 1000), (300, 4096, 300)],
    ids=["fallback", "fallback_capped_at_max_seq_len", "avg_seq_len"],
)
def test_the_pools_are_split_for_the_typical_request_kv_cache_manager_v2_uses(
    monkeypatch, avg_seq_len, max_seq_len, tokens
):
    """Not the hybrid manager's half of `max_seq_len`: the windows take a slot per request, and
    the attention pools keep the split they have on `KVCacheManagerV2`."""
    manager = cpu_manager(monkeypatch, max_seq_len=max_seq_len)
    assert manager._get_typical_request_capacity(KvCacheConfig(avg_seq_len=avg_seq_len)) == tokens


def test_a_request_without_a_slot_is_an_error(monkeypatch):
    manager = cpu_manager(monkeypatch)
    give_slots(manager, {7: 3, 8: 0})
    assert manager.state_slots([8, 7]) == [0, 3]
    with pytest.raises(RuntimeError, match="request 9 holds no short-convolution slot"):
        manager.state_slots([7, 9])


# ------------------------------------------------------------------------------- step buffers


def _staged(monkeypatch, sliding, full, cached, new):
    """Stage one step of requests 0.. on a manager whose base returns these page rows; the step
    buffers' rows `[kind][R, W]` and slots."""
    manager = cpu_manager(
        monkeypatch, tokens_per_block=_TOKENS_PER_BLOCK, sliding_window_size=_WINDOW
    )
    stub_pages(manager, sliding, full)
    request_ids = list(range(len(cached)))
    give_slots(manager, {r: 5 - r for r in request_ids})
    manager.stage_step(request_ids, cached, new)
    width = max(-(-(c + n) // _TOKENS_PER_BLOCK) for c, n in zip(cached, new))
    rows = len(cached)
    tables = manager.step_tables[:, :rows, :width].tolist()
    return manager, tables, manager.step_slots[:rows].tolist()


@pytest.mark.parametrize("history", [20, 23], ids=["window_starts_in_block_3", "in_block_4"])
def test_pages_recycled_before_the_window_are_not_read(monkeypatch, history):
    """A decode step at `history` reads tokens `history - 7 .. history`: from block 3 at 20 and
    from block 4 at 23, where block 3 may be gone too."""
    first = (history + 1 - _WINDOW) // _TOKENS_PER_BLOCK
    sliding = [-1] * first + list(range(first, 6))
    manager, (sliding_table, full_table), slots = _staged(
        monkeypatch,
        sliding=[sliding, [10, 11]],
        full=[list(range(6)), [10, 11]],
        cached=[history, 0],
        new=[1, 6],
    )
    # A table is as wide as the step's longest read; a shorter request's row ends in -1.
    assert sliding_table == [sliding, [10, 11, -1, -1, -1, -1]]
    assert full_table == [list(range(6)), [10, 11, -1, -1, -1, -1]]
    assert slots == [5, 4]


@pytest.mark.parametrize(
    "sliding, full, hole",
    [
        ([-1, -1, -1, -1, 4, 5], list(range(6)), "layer 0: request 0 reads KV cache block 3,"),
        ([-1, -1, -1, 3, 4, 5], [-1, 1, 2, 3, 4, 5], "layer 1: request 0 reads KV cache block 0,"),
        ([-1, -1, -1, 3, 4, 5], [0, 1, 2, 3, 4], "layer 0: request 0 reads KV cache block 5,"),
    ],
    ids=["sliding_page_inside_the_window", "global_page", "row_shorter_than_the_read"],
)
def test_a_missing_page_the_step_reads_is_an_error(monkeypatch, sliding, full, hole):
    with pytest.raises(RuntimeError, match=re.escape(hole)):
        _staged(monkeypatch, sliding=[sliding], full=[full], cached=[20], new=[1])


@pytest.mark.parametrize(
    "history, chunk, first_block",
    [(10, 6, 0), (20, 6, 3), (30, 2, 5)],
    ids=["window_reaches_block_0", "window_starts_in_block_3", "window_starts_in_block_5"],
)
def test_a_prefill_chunk_reads_the_window_of_its_first_token(
    monkeypatch, history, chunk, first_block
):
    """A chunk of `chunk` tokens after `history` cached ones reads keys from `history - 7` on:
    the window of its first token, which the manager keeps."""
    blocks = -(-(history + chunk) // _TOKENS_PER_BLOCK)
    kept = [-1] * first_block + list(range(first_block, blocks))
    _, (sliding_table, _), _ = _staged(
        monkeypatch, sliding=[kept], full=[list(range(blocks))], cached=[history], new=[chunk]
    )
    assert sliding_table == [kept]
    if first_block < blocks - 1:
        recycled = [-1] * (first_block + 1) + kept[first_block + 1 :]
        with pytest.raises(RuntimeError, match=f"reads KV cache block {first_block},"):
            _staged(
                monkeypatch,
                sliding=[recycled],
                full=[list(range(blocks))],
                cached=[history],
                new=[chunk],
            )


@pytest.mark.parametrize("moved", [False, True], ids=["shared", "layer_1_elsewhere"])
def test_the_first_step_checks_that_a_window_kinds_layers_share_pages(monkeypatch, moved):
    """The step tables hold one table per window kind, read by every layer of that kind. Layers 0
    and 1 slide and layer 2 is global; layer 1's pages must be layer 0's."""
    manager = cpu_manager(
        monkeypatch,
        tokens_per_block=_TOKENS_PER_BLOCK,
        sliding_window_size=_WINDOW,
        num_hidden_layers=3,
        local_layer_ids=[0, 1],
    )
    stub_pages(manager, sliding=[[0, 1, 2]], full=[[3, 4, 5]])
    pages_of_kind = manager.get_batch_cache_indices

    def pages(request_ids, layer_idx=None, num_blocks_per_seq=None):
        rows = pages_of_kind(request_ids, layer_idx, num_blocks_per_seq)
        return [[p + 10 for p in row] for row in rows] if moved and layer_idx == 1 else rows

    manager.get_batch_cache_indices = pages
    give_slots(manager, {0: 0})
    if moved:
        with pytest.raises(RuntimeError, match="layer 1's KV cache pages differ from layer 0's"):
            manager.stage_step([0], [8], [1])
    else:
        manager.stage_step([0], [8], [1])
        assert manager.step_tables[:, 0, :3].tolist() == [[0, 1, 2], [3, 4, 5]]


def test_a_step_beyond_the_buffers_is_an_error(monkeypatch):
    manager = cpu_manager(monkeypatch, max_batch_size=2)
    rows = manager.step_slots.shape[0]
    with pytest.raises(RuntimeError, match=f"exceeds the {rows} rows"):
        manager.stage_step(list(range(rows + 1)), [0] * (rows + 1), [1] * (rows + 1))
    stub_pages(manager, [list(range(17))], [list(range(17))])
    give_slots(manager, {0: 0})
    with pytest.raises(RuntimeError, match="reads 17 KV cache blocks; the step tables hold 16"):
        manager.stage_step([0], [64], [1])

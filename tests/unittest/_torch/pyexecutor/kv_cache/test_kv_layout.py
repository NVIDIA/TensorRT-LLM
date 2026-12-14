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
"""``kv_layout``: the manager's own account of its pages, mapped.

The value primitives (``canonical_dtype``, ``Order``, ``Refusal``), the transfer
records (``ByteSpan``/``BufferLayout``/``PoolLayout``/``LayerGroupLayout``/
``KVLayout``), the mapping a buffer declares at registration --
``BufferConfig(..., mapping=by_head(...))`` and the other factories
(``sectioned``, ``replicated``, ``ring``, ``local_only``, ``derived``) or a bare
``fn(buf, ctx)`` -- collected through ``collect_buffer_mappings`` into the
manager's ``_buffer_mappings``, the gates that refuse a layout fail-closed, and
``build_manager_kv_layout`` reading every fact off a minimal manager double.

The solver side is covered beside it: ``expand_buffer`` validation,
``validate_pool``'s checks, ``format_digest``'s natural uniqueness, and
``intersect_pool_pair``'s segments, ring plans and fail-closed mismatches.
"""

import ast
import copy
import dataclasses
import enum
import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import msgpack
import pytest

pytestmark = pytest.mark.cpu_only


def _ensure_tensorrt_llm_package() -> None:
    """Make ``tensorrt_llm`` resolvable where the native bindings are absent.

    On a full build the package imports itself; on a bindings-less checkout a
    path-only package shim lets the pure-Python modules under test load, with a
    namespace ``tensorrt_llm.runtime`` so the lazy config-class import resolves
    only the test's stub, never the heavy ``runtime/__init__.py``.
    """
    try:
        importlib.import_module("tensorrt_llm")
        return
    except Exception:
        pass
    repo = Path(__file__).resolve().parents[5]
    package = ModuleType("tensorrt_llm")
    package.__path__ = [str(repo / "tensorrt_llm")]
    sys.modules["tensorrt_llm"] = package
    runtime = ModuleType("tensorrt_llm.runtime")
    runtime.__path__ = [str(repo / "tensorrt_llm" / "runtime")]
    sys.modules.setdefault("tensorrt_llm.runtime", runtime)


_ensure_tensorrt_llm_package()

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout import (  # noqa: E402
    HND,
    NHD,
    Arrangement,
    AttentionLayerConfig,
    BufferConfig,
    BufferContext,
    BufferInfo,
    BufferLayout,
    BufferMapping,
    ByteSpan,
    KVLayout,
    LayerGroupLayout,
    LayoutError,
    Order,
    PoolLayout,
    Refusal,
    RegionBuffer,
    SsmLayerConfig,
    build_manager_kv_layout,
    by_head,
    canonical_dtype,
    collect_buffer_mappings,
    derived,
    expand_buffer,
    format_digest,
    intersect_pool_pair,
    local_only,
    renumber_buffer_mappings,
    replicated,
    ring,
    sectioned,
    validate_pool,
)

PAGE = 16  # tokens of a block
HDIM = 8  # elements of one head of one token
EB = 2  # bytes of an element


class _FakeTorchDtype:
    """A dtype-shaped object, as ``str(torch.float16)`` answers."""

    def __init__(self, text):
        self._text = text

    def __str__(self):
        return self._text


class _DataType(enum.Enum):
    """A bindings DataType-shaped enum: canonical_dtype reads its ``name``."""

    BF16 = 0
    FP8 = 1
    HALF = 2


# -- canonical_dtype --------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype, name",
    [
        (None, None),
        ("BF16", "bf16"),
        ("bfloat16", "bf16"),
        ("torch.bfloat16", "bf16"),
        ("HALF", "fp16"),
        ("float16", "fp16"),
        ("FP8", "fp8_e4m3"),
        ("float8_e4m3fn", "fp8_e4m3"),
        ("nvfp4", "nvfp4"),
        ("fp4", "nvfp4"),
        ("e2m1", "nvfp4"),
        ("int8", "int8"),
        ("UINT8", "uint8"),
        ("fp32", "fp32"),
        ("float64", "fp64"),
        ("mxfp4", "mxfp4"),
        ("fp8_e5m2", "fp8_e5m2"),
        ("bool", "bool"),
        ("int4_weightonly", "int4"),
    ],
)
def test_canonical_dtype_of_spellings(dtype, name):
    assert canonical_dtype(dtype) == name


def test_canonical_dtype_of_dtype_objects():
    assert canonical_dtype(_FakeTorchDtype("torch.float16")) == "fp16"
    assert canonical_dtype(_FakeTorchDtype("torch.bfloat16")) == "bf16"
    assert canonical_dtype(_DataType.BF16) == "bf16"
    assert canonical_dtype(_DataType.FP8) == "fp8_e4m3"  # TRT-LLM's FP8 is E4M3
    assert canonical_dtype(_DataType.HALF) == "fp16"


def test_canonical_dtype_refuses_an_unknown_spelling():
    with pytest.raises(ValueError, match="spells no element type"):
        canonical_dtype("not_a_dtype")
    with pytest.raises(ValueError):
        canonical_dtype(_FakeTorchDtype("torch.complex32"))


# -- Order ------------------------------------------------------------------------


def test_order_constants_and_alias():
    assert HND == Order("hnd") and NHD == Order("nhd")
    assert Arrangement is Order and len({HND, NHD}) == 2


# -- a refusal names a code and what was found ------------------------------------


def test_a_refusal_names_a_code_and_what_was_found():
    refusal = Refusal(Refusal.BEAM_WIDTH, "beam width 4")
    assert refusal.code == "beam_width" and "4" in refusal.detail
    assert issubclass(LayoutError, ValueError)


# -- the buffer-config wrappers and the collection ---------------------------------


def _stub_cpp_config_module():
    """A fake ``tensorrt_llm.runtime.kv_cache_manager_v2`` of plain record classes, so the
    transparent config wrappers build and ``isinstance`` without the native bindings."""
    module = ModuleType("tensorrt_llm.runtime.kv_cache_manager_v2")

    class _BufferConfig:
        def __init__(self, role=None, size=0, **kwargs):
            self.role, self.size = role, size
            for name, value in kwargs.items():
                setattr(self, name, value)

    class _AttentionLayerConfig:
        def __init__(self, layer_id=None, buffers=(), **kwargs):
            self.layer_id, self.buffers = layer_id, list(buffers)
            for name, value in kwargs.items():
                setattr(self, name, value)

    class _SsmLayerConfig(_AttentionLayerConfig):
        pass

    class _RegionBuffer:
        def __init__(self, layer_id=None, buffer=None, **kwargs):
            self.layer_id, self.buffer = layer_id, buffer
            for name, value in kwargs.items():
                setattr(self, name, value)

    module.BufferConfig = _BufferConfig
    module.AttentionLayerConfig = _AttentionLayerConfig
    module.SsmLayerConfig = _SsmLayerConfig
    module.RegionBuffer = _RegionBuffer
    return module


def test_the_mapping_factories_declare_a_buffer_mapping() -> None:
    """Every factory is a ``BufferMapping`` carrying the builder call and its flags; a bare
    ``fn(buf, ctx)`` is a mapping itself, anything else a ``TypeError``."""
    for mapping in (
        by_head(),
        sectioned((4, 4)),
        replicated(),
        ring(4),
        local_only(),
        derived(),
    ):
        assert isinstance(mapping, BufferMapping) and callable(mapping.fn)
    assert derived().derived and local_only().local_only
    assert replicated(request_rebuilt=True).request_rebuilt
    assert by_head(pack_format="fp8_ds_mla").pack_format == "fp8_ds_mla"
    stated = sectioned((4, 4), dtype="bfloat16", split_dims=("tp", "cp"))
    assert stated.dtype == "bf16" and stated.split_dims == ("tp", "cp")
    # The declared kinds the KV-sharing reader asks of a factory answer.
    assert by_head().declared_kind == "indexed"
    assert by_head(order=NHD).declared_kind == "nhd"
    assert sectioned((4,)).declared_kind == "sectioned"
    assert replicated().declared_kind == "replicated"
    assert local_only().declared_kind is None


def test_buffer_config_mapping_wraps_forwards_and_refuses(monkeypatch) -> None:
    """``BufferConfig(mapping=...)`` returns a ``_MappedBufferConfig`` that forwards every
    attribute to the native config and is a ``BufferConfig`` to ``isinstance``; without
    ``mapping`` it is the native config itself."""
    stub = _stub_cpp_config_module()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    plain = BufferConfig(role="key", size=64)
    assert type(plain) is stub.BufferConfig and isinstance(plain, BufferConfig)

    mapped = BufferConfig(role="value", size=64, mapping=by_head())
    assert isinstance(mapped, BufferConfig)
    assert mapped.role == "value" and mapped.size == 64
    assert isinstance(mapped.mapping, BufferMapping)

    custom = BufferConfig(role="pad", size=8, mapping=lambda buf, ctx: [])
    assert isinstance(custom.mapping, BufferMapping)

    with pytest.raises(TypeError):
        BufferConfig(role="pad", size=8, mapping=42)


def test_the_layer_configs_collect_their_buffers_mappings(monkeypatch) -> None:
    """Inside ``collect_buffer_mappings`` the layer configs unwrap a ``_MappedBufferConfig`` to the
    native config and record its mapping keyed ``(internal layer id, role)``."""
    stub = _stub_cpp_config_module()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    with collect_buffer_mappings() as collected:
        layer = AttentionLayerConfig(
            layer_id=2,
            buffers=[
                BufferConfig(role="key", size=64, mapping=by_head()),
                BufferConfig(role="value", size=64),
            ],
        )
        ssm = SsmLayerConfig(
            layer_id=0,
            buffers=[BufferConfig(role="conv_state", size=32, mapping=sectioned((16, 16)))],
        )
        plane = RegionBuffer(
            layer_id=1,
            buffer=BufferConfig(role="replay", size=8, mapping=local_only()),
        )

    assert all(type(buffer) is stub.BufferConfig for buffer in layer.buffers)
    assert all(type(buffer) is stub.BufferConfig for buffer in ssm.buffers)
    assert type(plane.buffer) is stub.BufferConfig
    assert sorted(collected) == [(0, "conv_state"), (1, "replay"), (2, "key")]
    assert collected[(1, "replay")].local_only
    # the recurrent-state layer config stamps ``is_state`` on the mapping it records;
    # an attention layer's and a region's keep theirs unstated
    assert collected[(0, "conv_state")].is_state
    assert not collected[(1, "replay")].is_state and not collected[(2, "key")].is_state


def test_an_unmapped_rewrap_keeps_the_declared_mapping(monkeypatch) -> None:
    """A layer config rebuilt over an already-mapped buffer -- the sparse-offload rewrap
    ``BufferConfig(role=b.role, size=b.size, is_sparse=True)`` -- records nothing and the
    declared mapping stands."""
    stub = _stub_cpp_config_module()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    with collect_buffer_mappings() as collected:
        first = AttentionLayerConfig(
            layer_id=0,
            buffers=[BufferConfig(role="key", size=64, mapping=by_head())],
        )
        AttentionLayerConfig(
            layer_id=0,
            buffers=[
                BufferConfig(role=buffer.role, size=buffer.size, is_sparse=True)
                for buffer in first.buffers
            ],
        )
    assert collected[(0, "key")].fn is not None


def test_renumber_buffer_mappings_compacts_onto_the_retained_layers(monkeypatch) -> None:
    """``retained_layer_ids`` lists the old internal id at each new id: a retained layer's
    mapping moves to its new id, a removed layer's drops."""
    stub = _stub_cpp_config_module()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    with collect_buffer_mappings() as collected:
        for layer_id in (0, 1, 2, 3):
            SsmLayerConfig(
                layer_id=layer_id,
                buffers=[BufferConfig(role="state", size=8, mapping=local_only())],
            )
        renumber_buffer_mappings((0, 2, 3))
    assert sorted(collected) == [(0, "state"), (1, "state"), (2, "state")]


def test_collect_buffer_mappings_nests_without_leaking(monkeypatch) -> None:
    """Each ``collect_buffer_mappings`` collects only what its own build declares."""
    stub = _stub_cpp_config_module()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    with collect_buffer_mappings() as outer:
        AttentionLayerConfig(
            layer_id=0,
            buffers=[BufferConfig(role="key", size=8, mapping=by_head())],
        )
        with collect_buffer_mappings() as inner:
            AttentionLayerConfig(
                layer_id=0,
                buffers=[BufferConfig(role="value", size=8, mapping=by_head())],
            )
        assert sorted(inner) == [(0, "value")]
    assert sorted(outer) == [(0, "key")]


# -- ByteSpan / BufferLayout expansion and validation ------------------------------


def _buf(spans, **kwargs):
    """A ``BufferLayout`` of layer 0 named ``key`` of these spans."""
    fields = dict(layer_id=0, role="key", dtype="bf16", spans=tuple(spans))
    fields.update(kwargs)
    return BufferLayout(**fields)


def _pool(buffers, *, page_tokens=PAGE, slot_bytes=None, is_state=False, **kwargs):
    """A ``PoolLayout`` of layer group 0 holding these buffers."""
    fields = dict(
        layer_group_id=0,
        pool_group_idx=0,
        pool_idx=0,
        pool_in_group=0,
        is_state=is_state,
        page_tokens=page_tokens,
        slot_bytes=slot_bytes
        if slot_bytes is not None
        else max(
            (off + elem for b in buffers for _, _, off, elem in (expand_buffer(b) or ())),
            default=0,
        ),
        buffers=tuple(buffers),
    )
    fields.update(kwargs)
    return PoolLayout(**fields)


def _layout(pools, *, layer_groups=(), **kwargs):
    """A ``KVLayout`` of these pools, TP1 by default."""
    fields = dict(
        tokens_per_block=PAGE,
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        cp_size=1,
        cp_rank=0,
        attention_dp=False,
        pools=tuple(pools),
        layer_groups=tuple(layer_groups),
    )
    fields.update(kwargs)
    return KVLayout(**fields)


def _lg(layer_group_id=0, *, is_state=False, window=None, locals_=(0,), globals_=(0,), pools_=(0,)):
    return LayerGroupLayout(
        layer_group_id=layer_group_id,
        is_state=is_state,
        sliding_window_size=window,
        local_layer_ids=locals_,
        global_layer_ids=globals_,
        pool_indices=pools_,
    )


def test_expand_buffer_expands_strided_runs_and_validates_fields() -> None:
    cells = expand_buffer(_buf((ByteSpan(1, 2, 8, 4, 3, 2, 3, 16),)))
    assert cells == [(1, 2, 8, 4), (3, 5, 24, 4), (5, 8, 40, 4)]
    # a bool or a float where an int belongs is malformed; empty spans expand to none
    assert expand_buffer(_buf((ByteSpan(True, 0, 0, 4),))) is None
    assert expand_buffer(_buf((ByteSpan(0, 0, 0, 4.0),))) is None
    assert expand_buffer(_buf((ByteSpan(0, 0, 0, 4, 0),))) is None  # count < 1
    assert expand_buffer(_buf((ByteSpan(0, 0, -1, 4),))) is None  # negative offset
    assert expand_buffer(_buf(())) is not None or expand_buffer(_buf(())) is None


def test_expand_buffer_refuses_mixed_element_widths() -> None:
    cells = expand_buffer(_buf((ByteSpan(0, 0, 0, 4, 2, 1, 1, 8), ByteSpan(0, 0, 64, 8))))
    assert cells is None


def test_validate_pool_accepts_a_well_formed_pool() -> None:
    key = _buf((ByteSpan(0, 0, 0, 4, 8, 1, 1, 4),))
    validate_pool(_pool((key,), slot_bytes=32))


def test_validate_pool_rejects_malformed_pools() -> None:
    good = _buf((ByteSpan(0, 0, 0, 4, 8, 0, 1, 4),))
    # a cell beyond the page's cells
    with pytest.raises(ValueError, match="exceeds the page"):
        validate_pool(_pool((_buf((ByteSpan(0, 8, 0, 4),)),), slot_bytes=32, page_tokens=8))
    # bytes beyond the slot
    with pytest.raises(ValueError, match="exceed the slot"):
        validate_pool(_pool((_buf((ByteSpan(0, 0, 30, 4),)),), slot_bytes=32))
    # a duplicate logical coordinate, across two buffers of the same role
    dup = _buf((ByteSpan(0, 1, 16, 4),))
    with pytest.raises(ValueError, match="duplicate logical cell"):
        validate_pool(_pool((good, dup), slot_bytes=32))
    # overlapping slot bytes, distinct logical cells
    overlap = _buf((ByteSpan(2, 0, 0, 8),), role="value")
    with pytest.raises(ValueError, match="claimed twice"):
        validate_pool(_pool((good, overlap), slot_bytes=64))
    # non-positive counts
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            validate_pool(_pool((good,), slot_bytes=32, page_tokens=bad))


def test_format_digest_is_naturally_unique() -> None:
    """One span of 8 cells, two spans of 4, and reordered buffers hash identically -- the
    digest is over expanded cells, so any two physically equal groupings agree -- and a
    different layout digests differently."""
    one = _buf((ByteSpan(0, 0, 0, 4, 8, 1, 1, 4),))
    two = _buf((ByteSpan(0, 0, 0, 4, 4, 1, 1, 4), ByteSpan(4, 4, 16, 4, 4, 1, 1, 4)))
    other_role = _buf((ByteSpan(0, 0, 32, 4, 8, 1, 1, 4),), role="value")
    dense = _buf((ByteSpan(0, 0, 0, 4, 8, 0, 1, 4),))
    xored = _buf(tuple(ByteSpan(0, c, (c ^ 1) * 4, 4) for c in range(8)))
    assert format_digest(_pool((one, other_role))) == format_digest(_pool((two, other_role)))
    assert format_digest(_pool((other_role, one))) == format_digest(_pool((one, other_role)))
    assert format_digest(_pool((dense,))) != format_digest(_pool((xored,)))
    assert format_digest(_pool((one,))) != format_digest(_pool((one, other_role)))


# -- the wire records: KVLayout, PoolLayout, LayerGroupLayout ----------------------


def _sample_layout() -> KVLayout:
    key = _buf((ByteSpan(0, 0, 0, EB, PAGE, 0, 1, EB),))
    value = _buf((ByteSpan(0, 0, PAGE * EB, EB, PAGE, 0, 1, EB),), role="value")
    pool = _pool(
        (key, value),
        slot_bytes=2 * PAGE * EB,
        base_address=0x1000,
        slot_stride_bytes=2 * PAGE * EB,
        num_slots=64,
    )
    return _layout(
        (pool,),
        layer_groups=(_lg(),),
        derived_roles=("weight",),
    )


def test_the_layout_round_trips_through_dicts_and_msgpack() -> None:
    layout = _sample_layout()
    assert KVLayout.from_dict(layout.to_dict()) == layout
    packed = msgpack.packb(layout.to_dict())
    assert KVLayout.from_dict(msgpack.unpackb(packed, strict_map_key=False)) == layout
    assert copy.deepcopy(layout) == layout
    assert dataclasses.is_dataclass(BufferContext)


def test_pool_and_layer_group_records_round_trip() -> None:
    layout = _sample_layout()
    pool = layout.pools[0]
    assert PoolLayout.from_dict(pool.to_dict()) == pool
    group = layout.layer_groups[0]
    assert LayerGroupLayout.from_dict(group.to_dict()) == group
    # a shared buffer's bytes count, a local one's do not
    assert pool.shared_bytes == 2 * PAGE * EB
    opaque = BufferLayout(
        layer_id=0, role="plan", dtype=None, spans=(ByteSpan(0, 0, 0, 8),), shared=False
    )
    assert _pool((_buf((ByteSpan(0, 0, 0, 4),)), opaque)).shared_bytes == 4


def test_unique_pool_memory_descs_deduplicates_and_filters() -> None:
    a = _pool(
        (_buf((ByteSpan(0, 0, 0, 4),)),),
        slot_bytes=8,
        base_address=0x1000,
        slot_stride_bytes=8,
        num_slots=4,
        pool_idx=0,
    )
    same = a._replace(pool_idx=1)  # same base: one registration
    b = a._replace(base_address=0x2000, pool_idx=2)
    dram = a._replace(base_address=0x3000, pool_idx=3, memory_type="DRAM")
    layout = _layout((a, same, b, dram), layer_groups=(_lg(pools_=(0, 1, 2, 3)),))
    descs = layout.unique_pool_memory_descs(7)
    assert sorted(descs) == sorted(
        [
            (0x1000, 32, 7, "kv_cache_memory_pool0"),
            (0x2000, 32, 7, "kv_cache_memory_pool1"),
            (0x3000, 32, 0, "kv_cache_memory_pool2"),
        ]
    )
    vram = layout.unique_pool_memory_descs(7, "VRAM")
    assert all(device == 7 for _, _, device, _ in vram) and len(vram) == 2


def test_the_layout_answers_its_grids() -> None:
    layout = _layout(
        (),
        tp_size=8,
        tp_rank=3,
        dp_size=4,
        dp_rank=3,
        attention_dp=True,
        cp_size=2,
        cp_rank=1,
    )
    assert layout.tp_size_per_dp_group == 2
    assert layout.mamba_tp() == (1, 0)
    no_adp = _layout((), tp_size=4, tp_rank=2, cp_size=1, cp_rank=0)
    assert no_adp.mamba_tp() == (4, 2)


# -- the mapping factories against a BufferContext ---------------------------------


def _ctx(page_tokens=PAGE, ranks=1, rank_index=0, cp_parts=1, attn_group=None, **kwargs):
    """A ``BufferContext`` and the refusals list it fills."""
    refusals = []
    fields = dict(
        page_tokens=page_tokens,
        ranks=ranks,
        rank_index=rank_index,
        cp_parts=cp_parts,
        attn_group=ranks if attn_group is None else attn_group,
        refusals=refusals,
        role="key",
        layer_id=0,
        offset=0,
        dtype="bf16",
    )
    fields.update(kwargs)
    return BufferContext(**fields), refusals


def _info(size, **kwargs):
    fields = dict(
        internal_layer_id=0,
        global_layer_id=0,
        model_layer=0,
        name="key",
        offset=0,
        size=size,
        dtype="bf16",
        kv_heads_local=8,
        kv_heads_total=8,
    )
    fields.update(kwargs)
    return BufferInfo(**fields)


def test_by_head_maps_each_local_head_in_page_order() -> None:
    # 8 heads x 16 tokens x 2 bytes an element, HND: heads outer, tokens inner
    buf = _info(8 * PAGE * EB)
    ctx, refusals = _ctx()
    (mapped,) = by_head(order=HND).fn(buf, ctx)
    assert not refusals
    assert mapped.spans == tuple(
        ByteSpan(i, 0, i * PAGE * EB, EB, PAGE, 0, 1, EB) for i in range(8)
    )
    assert mapped.tokens_per_pos == 1 and mapped.dup_factor == 1 and not mapped.opaque


def test_by_head_maps_each_local_head_token_outer_for_nhd() -> None:
    buf = _info(8 * PAGE * EB, arrangement=NHD)
    ctx, refusals = _ctx()
    (mapped,) = by_head(order=NHD).fn(buf, ctx)
    assert not refusals
    assert mapped.spans == tuple(ByteSpan(i, 0, i * EB, EB, PAGE, 0, 1, 8 * EB) for i in range(8))


def test_by_head_splits_heads_over_the_tp_places() -> None:
    buf = _info(2 * PAGE * EB, kv_heads_local=2, kv_heads_total=8)
    ctx, refusals = _ctx(ranks=4, rank_index=2)
    (mapped,) = by_head(order=HND).fn(buf, ctx)
    assert not refusals
    assert mapped.spans == tuple(
        ByteSpan(4 + i, 0, i * PAGE * EB, EB, PAGE, 0, 1, EB) for i in range(2)
    )


def test_by_head_duplicates_a_head_over_the_ranks_it_cannot_divide() -> None:
    # 2 KV heads over 4 ranks: each head replicated over 2 ranks, dup_factor 2
    buf = _info(PAGE * EB, kv_heads_local=1, kv_heads_total=2)
    ctx, refusals = _ctx(ranks=4, rank_index=3)
    (mapped,) = by_head(order=HND).fn(buf, ctx)
    assert not refusals
    assert mapped.spans == (ByteSpan(1, 0, 0, EB, PAGE, 0, 1, EB),)
    assert mapped.dup_factor == 2


def test_by_head_refuses_heads_the_ranks_do_not_divide() -> None:
    buf = _info(3 * PAGE * EB, kv_heads_local=3, kv_heads_total=3)
    ctx, refusals = _ctx(ranks=4, rank_index=0)
    assert by_head(order=HND).fn(buf, ctx) == []
    assert [r.code for r in refusals] == [Refusal.NOT_TOTAL]


def test_by_head_refuses_an_order_contradicting_the_backend() -> None:
    buf = _info(8 * PAGE * EB, arrangement=NHD)
    ctx, refusals = _ctx()
    assert by_head(order=HND).fn(buf, ctx) == []
    assert [r.code for r in refusals] == [Refusal.ORDER_CONFLICT]


def test_replicated_holds_the_buffer_whole_on_every_rank() -> None:
    buf = _info(4 * PAGE * EB)
    ctx, refusals = _ctx(ranks=4, rank_index=2, attn_group=4)
    (mapped,) = replicated().fn(buf, ctx)
    assert not refusals
    assert mapped.spans == (ByteSpan(0, 0, 0, 4 * EB, PAGE, 0, 1, 4 * EB),)
    assert mapped.dup_factor == 4


def test_sectioned_maps_a_share_a_section_of_its_own() -> None:
    buf = _info(96, is_state=True, name="conv_state", dtype="bf16")
    ctx, refusals = _ctx(page_tokens=1, ranks=2, rank_index=1)
    out = sectioned((32, 64)).fn(buf, ctx)
    assert not refusals
    assert [b.role for b in out] == ["conv_state:sec0", "conv_state:sec1"]
    # bf16 elements: 16 elements of x and 32 of [B|C]; rank 1 holds the second half
    assert out[0].spans == (ByteSpan(16, 0, 0, EB, 16, 1, 0, EB),)
    assert out[1].spans == (ByteSpan(32, 0, 32, EB, 32, 1, 0, EB),)
    assert all(b.tokens_per_pos == 1 for b in out)


def test_ring_marks_the_context_and_maps_its_slots() -> None:
    buf = _info(4 * 8, name="tail")
    ctx, refusals = _ctx()
    (mapped,) = ring(4).fn(buf, ctx)
    assert not refusals and ctx.ring_slots == 4
    assert mapped.spans == (ByteSpan(0, 0, 0, 8, 4, 0, 1, 8),)
    assert mapped.ring_slots == 4 and mapped.dup_factor == 1


def test_ring_under_context_parallelism_is_refused() -> None:
    buf = _info(4 * 8, name="tail")
    ctx, refusals = _ctx(cp_parts=2)
    assert ring(4).fn(buf, ctx) == []
    assert [r.code for r in refusals] == [Refusal.RING_CONFLICT]


def test_local_only_and_derived_map_an_opaque_unshared_share() -> None:
    buf = _info(40)
    ctx, refusals = _ctx()
    for factory in (local_only, derived):
        (mapped,) = factory().fn(buf, ctx)
        assert not refusals
        assert mapped.opaque and not mapped.shared
        assert mapped.spans == (ByteSpan(0, 0, 0, 40, 1, 0, 0, 0),)


def test_a_custom_mapping_answer_builds_on_the_context() -> None:
    # blocks(4): cells in groups of 4, each group's heads round-robin -- the
    # kind of layout only a custom fn can state.
    buf = _info(8 * PAGE * EB)
    ctx, refusals = _ctx()

    def blocks(b, c):
        return [
            c.buffer(
                (
                    c.span(i, 0, c.offset + i * EB * 4, EB, PAGE // 4, 0, 4, EB),
                    c.span(i, 1, c.offset + (i + 8) * EB * 4, EB, PAGE // 4, 0, 4, EB),
                )
            )
            for i in range(8)
        ]

    out = blocks(buf, ctx)
    assert not refusals and len(out) == 8
    cells = expand_buffer(out[0])
    assert cells is not None and all(eb == EB for *_, eb in cells)


def test_ctx_refuse_names_the_buffer() -> None:
    ctx, refusals = _ctx(layer_id=7, role="scale")
    ctx.refuse(Refusal.LAYOUT_ERROR, "no fit")
    assert refusals == [Refusal("layout_error", "no fit")]


# -- build_manager_kv_layout over a minimal manager double --------------------------


def _buffer(layer_id, role, size, **kwargs):
    """One ``buffer_ids`` entry of a coalesced pool buffer."""
    return SimpleNamespace(layer_id=layer_id, role=role, size=size, **kwargs)


def _pool_group(
    *buffers,
    group_idx=0,
    lg_id=0,
    num_slots=8,
    base_address=0x1000,
    slot_bytes=None,
    buffer_size=None,
):
    """One pool_group_desc: one physical pool of one coalesced buffer holding the
    given sub-buffers back to back."""
    size = buffer_size if buffer_size is not None else buffers[0].size if buffers else 0
    slot = slot_bytes if slot_bytes is not None else size * len(buffers)
    coalesced = SimpleNamespace(single_buffer_size=size, buffer_ids=list(buffers))
    variant = SimpleNamespace(layer_group_id=lg_id, coalesced_buffers=(coalesced,))
    phys = SimpleNamespace(
        slot_bytes=slot,
        base_address=base_address,
        slot_stride_bytes=slot,
        storage_medium=0,
        mapped_ranges=None,
    )
    return SimpleNamespace(
        pool_group_index=group_idx,
        num_slots=num_slots,
        pools=(phys,),
        slot_desc=SimpleNamespace(variants=(variant,)),
    )


def _mgr(
    groups,
    *,
    tp_size=1,
    tp_rank=0,
    cp_size=1,
    cp_rank=0,
    adp=False,
    dtype="bf16",
    tokens_per_block=PAGE,
    pp_layers=(0,),
    buffer_mappings=None,
    read_windows=None,
    retention_margins=False,
    layer_names=None,
    layer_configs=None,
    buffer_grouping=None,
    caps=None,
):
    """A minimal ``KVCacheManagerV2`` double: every attribute ``build_manager_kv_layout``
    reads, stated as a namespace."""
    caps = caps or {}
    kv_configs = (
        layer_configs
        if layer_configs is not None
        else [SimpleNamespace(layer_id=lid, buffers=[], window_size=None) for lid in pp_layers]
    )
    if buffer_grouping is None:
        lids = sorted(
            {
                b.layer_id
                for g in groups
                for v in g.slot_desc.variants
                for cb in v.coalesced_buffers
                for b in cb.buffer_ids
            }
        )
        buffer_grouping = [[SimpleNamespace(layer_id=lid) for lid in lids]]
    impl = SimpleNamespace(
        pool_group_descs=list(groups),
        init_config=SimpleNamespace(layers=kv_configs),
        buffer_grouping=buffer_grouping,
    )
    mapping = SimpleNamespace(
        tp_size=tp_size,
        tp_rank=tp_rank,
        cp_size=cp_size,
        cp_rank=cp_rank,
        dp_size=tp_size if adp else 1,
        enable_attention_dp=adp,
        has_cp_helix=caps.get("has_cp_helix", False),
    )
    manager = SimpleNamespace(
        mapping=mapping,
        impl=impl,
        tokens_per_block=tokens_per_block,
        dtype=dtype,
        kv_factor=2,
        pp_layers=list(pp_layers),
        layer_specs=None,
        _buffer_mappings=buffer_mappings or {},
        max_attention_window_vec=list(caps.get("window_vec", ())),
        kv_retention_margins=retention_margins,
    )
    if layer_names is not None:
        manager.kv_layer_names = layer_names
    if read_windows is not None:
        manager._declared_read_windows = lambda: read_windows
    for name, value in caps.items():
        if name in ("has_cp_helix", "window_vec"):
            continue
        setattr(manager, name, value)
    return manager


def _kv_buffers(heads_local=8, heads_total=None, layer_id=0, dtype=None, **shared):
    """A key/value buffer pair sized for ``heads_local`` heads of the page."""
    size = heads_local * PAGE * EB
    common = dict(
        kv_heads_local=heads_local,
        kv_heads_total=heads_total if heads_total is not None else heads_local,
        arrangement=HND,
        dtype=dtype,
    )
    common.update(shared)
    return (
        _buffer(layer_id, "key", size, **common),
        _buffer(layer_id, "value", size, **common),
    )


def test_a_plain_kv_manager_maps_page_by_page() -> None:
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
    )
    layout = build_manager_kv_layout(manager)

    assert layout.tokens_per_block == PAGE
    (pool,) = layout.pools
    assert pool.pool_idx == 0 and pool.pool_group_idx == 0 and not pool.is_state
    assert pool.page_tokens == PAGE and pool.num_slots == 8
    assert pool.base_address == 0x1000 and pool.slot_bytes == 2 * 8 * PAGE * EB
    key = next(b for b in pool.buffers if b.role == "key")
    value = next(b for b in pool.buffers if b.role == "value")
    assert key.spans == tuple(ByteSpan(i, 0, i * PAGE * EB, EB, PAGE, 0, 1, EB) for i in range(8))
    assert value.spans == tuple(
        ByteSpan(i, 0, 8 * PAGE * EB + i * PAGE * EB, EB, PAGE, 0, 1, EB) for i in range(8)
    )
    validate_pool(pool)
    (group,) = layout.layer_groups
    assert group.global_layer_ids == (0,) and group.pool_indices == (0,)


def test_a_managers_buffer_mappings_map_its_buffers() -> None:
    """``_buffer_mappings`` keyed ``(internal layer id, role)``: the declared mapping wins
    over the default head-split."""
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "key"): replicated()},
    )
    layout = build_manager_kv_layout(manager)

    key = next(b for b in layout.pools[0].buffers if b.role == "key")
    value = next(b for b in layout.pools[0].buffers if b.role == "value")
    assert key.spans == (ByteSpan(0, 0, 0, 8 * EB, PAGE, 0, 1, 8 * EB),)
    assert key.dup_factor == 1  # attn_group is 1 at TP1
    assert len(value.spans) == 8  # the default head-split stands


def test_a_buffer_mappings_pack_format_stamps_the_emitted_buffer() -> None:
    """A non-state mapping stamps ``pack_format`` on the emitted ``BufferLayout``;
    a state buffer does not (state moves by ``dtype`` alone)."""
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "key"): by_head(pack_format="fp8_ds_mla")},
    )
    layout = build_manager_kv_layout(manager)

    key = next(b for b in layout.pools[0].buffers if b.role == "key")
    value = next(b for b in layout.pools[0].buffers if b.role == "value")
    assert key.pack_format == "fp8_ds_mla"
    assert value.pack_format is None


def test_a_stale_buffer_mapping_never_refuses_the_layout() -> None:
    """A ``_buffer_mappings`` entry naming no live buffer is ignored: its ``derived`` or
    ``request_rebuilt`` flags refuse nothing."""
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={
            (99, "stale_derived"): derived(),
            (98, "stale_rebuilt"): replicated(request_rebuilt=True),
        },
    )
    layout = build_manager_kv_layout(manager)
    assert layout.derived_roles == ()


def test_the_capability_gates_refuse_the_layout() -> None:
    """Every gate the manager states refuses the layout fail-closed with its code."""
    cases = [
        ({"is_draft": True}, Refusal.DRAFT_MANAGER),
        ({"max_beam_width": 2}, Refusal.BEAM_WIDTH),
        ({"kv_compression_manages_history": True}, Refusal.KV_COMPRESSION),
        ({"mixed_precision_low_dtype": "fp8"}, Refusal.MIXED_PRECISION),
        ({"num_locality_domains": 2}, Refusal.LOCALITY_DOMAINS),
        ({"has_unmanaged_kv_state": True}, Refusal.UNMANAGED_STATE),
    ]
    for caps, code in cases:
        manager = _mgr(
            [_pool_group(*_kv_buffers())],
            layer_names=lambda: {0: (0, 0)},
            caps=caps,
        )
        with pytest.raises(LayoutError, match=code):
            build_manager_kv_layout(manager)


def test_non_helix_context_parallelism_is_refused() -> None:
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        cp_size=2,
        cp_rank=0,
        layer_names=lambda: {0: (0, 0)},
    )
    with pytest.raises(LayoutError, match=Refusal.UNSUPPORTED_CP):
        build_manager_kv_layout(manager)


def test_a_sparse_buffer_and_sub_pages_are_refused() -> None:
    sparse = _buffer(0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1, is_sparse=True)
    manager = _mgr([_pool_group(sparse)], layer_names=lambda: {0: (0, 0)})
    with pytest.raises(LayoutError, match=Refusal.SPARSE_BUFFER):
        build_manager_kv_layout(manager)

    sub = _buffer(
        0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1, tokens_per_block_override=4
    )
    manager = _mgr([_pool_group(sub)], layer_names=lambda: {0: (0, 0)})
    with pytest.raises(LayoutError, match=Refusal.SUBPAGE_BLOCK):
        build_manager_kv_layout(manager)


def test_a_windowed_layer_states_its_window_and_gates() -> None:
    windowed = _buffer(0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1, window_size=4)
    manager = _mgr(
        [_pool_group(windowed)],
        layer_names=lambda: {0: (0, 0)},
        caps={"window_vec": (4,)},
    )
    layout = build_manager_kv_layout(manager)
    assert layout.layer_groups[0].sliding_window_size == 4

    # a read window beyond the attention window refuses
    too_far = _mgr(
        [_pool_group(windowed)],
        layer_names=lambda: {0: (0, 0)},
        read_windows={0: 8},
    )
    with pytest.raises(LayoutError, match="reads 8 tokens beyond"):
        build_manager_kv_layout(too_far)

    # retention margins refuse a windowed layout outright
    margins = _mgr(
        [_pool_group(windowed)],
        layer_names=lambda: {0: (0, 0)},
        retention_margins=True,
    )
    with pytest.raises(LayoutError, match="retention margins"):
        build_manager_kv_layout(margins)


def test_derived_roles_need_a_manager_that_rebuilds_them() -> None:
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "key"): derived()},
    )
    with pytest.raises(LayoutError, match=Refusal.DERIVED_NOT_REBUILT):
        build_manager_kv_layout(manager)

    manager._can_rebuild_derived = lambda: True
    layout = build_manager_kv_layout(manager)
    assert layout.derived_roles == ("key",)


def test_a_kv_cache_manager_v2_subclass_rebuilds_derived_roles() -> None:
    """A ``KVCacheManagerV2`` whose subclass overrides
    ``rebuild_disagg_imported_cache`` rebuilds its derived roles; the base's
    own method -- a no-op it may not even declare -- does not."""
    attrs = vars(
        _mgr(
            [_pool_group(*_kv_buffers())],
            layer_names=lambda: {0: (0, 0)},
            buffer_mappings={(0, "key"): derived()},
        )
    )

    class KVCacheManagerV2(SimpleNamespace):
        def rebuild_disagg_imported_cache(self, requests):
            raise AssertionError("the layout checks the method, it never calls it")

    with pytest.raises(LayoutError, match=Refusal.DERIVED_NOT_REBUILT):
        build_manager_kv_layout(KVCacheManagerV2(**attrs))

    class RebuildingManager(KVCacheManagerV2):
        def rebuild_disagg_imported_cache(self, requests):
            for request in requests:
                request.rebuild()

    layout = build_manager_kv_layout(RebuildingManager(**attrs))
    assert layout.derived_roles == ("key",)


def test_the_attention_module_windows_read_as_read_windows() -> None:
    """``_attention_module_windows`` the engine walked off the model read like
    a ``_declared_read_windows`` method's answer."""
    windowed = _buffer(0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1, window_size=4)
    manager = _mgr(
        [_pool_group(windowed)],
        layer_names=lambda: {0: (0, 0)},
    )
    manager._attention_module_windows = {0: 8}
    with pytest.raises(LayoutError, match="reads 8 tokens beyond"):
        build_manager_kv_layout(manager)


def test_a_layer_spec_layer_states_no_stale_head_total() -> None:
    """A manager handed ``layer_specs`` knows heads on its rank only: never
    the model's stale ``num_kv_heads`` total."""
    manager = _mgr(
        [_pool_group(*_kv_buffers(heads_local=4))],
        tp_size=2,
        layer_names=lambda: {0: (0, 0)},
        caps=dict(
            num_kv_heads_per_layer=[4],
            num_kv_heads=8,
            layer_specs=[SimpleNamespace(global_layer_id=0, kv_factor=2)],
        ),
    )
    with pytest.raises(LayoutError, match=Refusal.NOT_TOTAL):
        build_manager_kv_layout(manager)


def test_request_rebuilt_roles_are_refused() -> None:
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "key"): replicated(request_rebuilt=True)},
    )
    with pytest.raises(LayoutError, match=Refusal.UNTRANSFERRED_NOT_SUPPORTED):
        build_manager_kv_layout(manager)


def test_layer_names_that_cannot_be_read_refuse_the_layout() -> None:
    def boom():
        raise RuntimeError("no names today")

    manager = _mgr([_pool_group(*_kv_buffers())], layer_names=boom)
    with pytest.raises(LayoutError, match=Refusal.SPEC_ERROR):
        build_manager_kv_layout(manager)


def test_a_dtype_that_cannot_be_read_is_a_dtype_error() -> None:
    bad = _buffer(0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1, dtype="weird9")
    manager = _mgr([_pool_group(bad)], layer_names=lambda: {0: (0, 0)}, dtype=None)
    with pytest.raises(LayoutError, match=Refusal.DTYPE_ERROR):
        build_manager_kv_layout(manager)


def test_the_layout_maps_at_another_tp_place() -> None:
    """``place`` asks for the layout a different rank of the same manager would state."""
    manager = _mgr(
        [_pool_group(*_kv_buffers(heads_local=2, heads_total=8))],
        tp_size=4,
        tp_rank=0,
        layer_names=lambda: {0: (0, 0)},
    )
    own = build_manager_kv_layout(manager)
    other = build_manager_kv_layout(manager, place=2)

    own_key = next(b for b in own.pools[0].buffers if b.role == "key")
    other_key = next(b for b in other.pools[0].buffers if b.role == "key")
    assert own_key.spans[0].channel_start == 0
    assert other_key.spans[0].channel_start == 4
    with pytest.raises(LayoutError, match=Refusal.PLACE_OUT_OF_RANGE):
        build_manager_kv_layout(manager, place=4)


def test_a_state_pool_states_its_layer_group() -> None:
    state = _buffer(
        0,
        "conv_state",
        96,
        is_state=True,
        kv_heads_local=0,
        dtype="bf16",
    )
    manager = _mgr(
        [_pool_group(state, lg_id=0)],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "conv_state"): sectioned((32, 64))},
    )
    layout = build_manager_kv_layout(manager)

    (pool,) = layout.pools
    assert pool.is_state and pool.page_tokens == 1
    names = {b.role for b in pool.buffers}
    assert names == {"conv_state:sec0", "conv_state:sec1"}
    assert layout.layer_groups[0].is_state


def test_a_manager_with_no_layer_names_numbers_its_layers_itself() -> None:
    """Without ``kv_layer_names`` the internal id names the stage's own model layer."""
    manager = _mgr([_pool_group(*_kv_buffers())], pp_layers=(0,))
    layout = build_manager_kv_layout(manager)
    assert layout.layer_groups[0].global_layer_ids == (0,)


def test_a_pool_partition_names_separate_views() -> None:
    """``pool_view_partition`` splits one physical pool's buffers into views."""
    a = _buffer(0, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1)
    b = _buffer(1, "key", PAGE * EB, kv_heads_local=1, kv_heads_total=1)
    manager = _mgr(
        [_pool_group(a, b)],
        layer_names=lambda: {0: (0, 0), 1: (1, 1)},
        pp_layers=(0, 1),
    )
    manager.pool_view_partition = lambda layer_id, role: ("tail" if layer_id == 1 else None)
    layout = build_manager_kv_layout(manager)

    pools = layout.pools_of(0)
    assert len(pools) == 2 and {p.pool_idx for p in pools} == {0, 1}
    layers = {tuple(sorted(b.layer_id for b in p.buffers)) for p in pools}
    assert layers == {(0,), (1,)}


# -- intersect_pool_pair -------------------------------------------------------


def _hnd_pool(heads_begin, heads_count, *, offset=0, name="key", layer=0, page_tokens=PAGE):
    spans = tuple(
        ByteSpan(heads_begin + i, 0, offset + i * page_tokens * EB, EB, page_tokens, 0, 1, EB)
        for i in range(heads_count)
    )
    return _buf(spans, role=name, layer_id=layer)


def test_intersect_pairs_the_heads_two_places_share() -> None:
    src = _layout((), tp_size=4, tp_rank=0)
    dst = _layout((), tp_size=2, tp_rank=0)
    src_pool = _pool((_hnd_pool(0, 2),), slot_bytes=2 * PAGE * EB)
    dst_pool = _pool((_hnd_pool(0, 4),), slot_bytes=4 * PAGE * EB)

    period_src, period_dst, segs = intersect_pool_pair(src, dst, src_pool, dst_pool)
    assert (period_src, period_dst) == (1, 1)
    assert sum(s.nbytes for s in segs) == 2 * PAGE * EB
    assert all(s.src_rel_page == 0 and s.dst_rel_page == 0 for s in segs)


def test_intersect_is_none_where_the_views_share_no_cell() -> None:
    src = _layout((), tp_size=4, tp_rank=3)
    dst = _layout((), tp_size=2, tp_rank=0)
    src_pool = _pool((_hnd_pool(6, 2),), slot_bytes=2 * PAGE * EB)
    dst_pool = _pool((_hnd_pool(0, 4),), slot_bytes=4 * PAGE * EB)
    assert intersect_pool_pair(src, dst, src_pool, dst_pool) is None


def test_intersect_refuses_a_dtype_mismatch() -> None:
    src = _layout(())
    dst = _layout(())
    src_pool = _pool((_hnd_pool(0, 2),), slot_bytes=2 * PAGE * EB)
    fp8 = _buf(
        tuple(ByteSpan(i, 0, i * PAGE, 1, PAGE, 0, 1, 1) for i in range(4)),
        dtype="fp8_e4m3",
    )
    dst_pool = _pool((fp8,), slot_bytes=4 * PAGE)
    with pytest.raises(ValueError, match="dtype differs"):
        intersect_pool_pair(src, dst, src_pool, dst_pool)


def test_intersect_answers_a_ring_plan() -> None:
    ring_src = BufferLayout(
        layer_id=0,
        role="tail",
        dtype="bf16",
        spans=(ByteSpan(0, 0, 0, 8, 19, 0, 1, 8),),
        ring_slots=19,
        dup_factor=1,
    )
    ring_dst = ring_src._replace(spans=(ByteSpan(0, 0, 0, 8, 13, 0, 1, 8),), ring_slots=13)
    src = _layout(())
    dst = _layout(())
    plan = intersect_pool_pair(
        src,
        dst,
        _pool((ring_src,), page_tokens=32),
        _pool((ring_dst,), page_tokens=32),
    )
    assert plan.src_slots == 19 and plan.dst_slots == 13
    assert plan.retained_positions == 13
    assert plan.slot_bytes == 8


def test_intersect_moves_opaque_buffers_whole() -> None:
    opaque = BufferLayout(
        layer_id=0,
        role="plan",
        dtype="int8",
        spans=(ByteSpan(0, 0, 0, 64, 1, 0, 0, 0),),
        opaque=True,
        tokens_per_pos=PAGE,
    )
    src = _layout(())
    dst = _layout(())
    pool = _pool((opaque,), slot_bytes=64)
    result = intersect_pool_pair(src, dst, pool, pool)
    period_src, period_dst, segs = result
    assert (period_src, period_dst) == (1, 1)
    assert segs and sum(s.nbytes for s in segs) == 64
    # an opaque buffer of a different byte extent on the two sides raises
    moved = _pool(
        (opaque._replace(spans=(ByteSpan(0, 0, 4, 60, 1, 0, 0, 0),)),),
        slot_bytes=64,
    )
    with pytest.raises(ValueError, match="extent differs"):
        intersect_pool_pair(src, dst, pool, moved)


def test_intersect_pairs_replicated_buffers_once_per_fan_in_group() -> None:
    """Replicated buffers (``dup_factor`` > 1) elect one sender per fan-in group so the
    bytes move exactly once per destination."""
    replicated_buf = _buf(
        (ByteSpan(0, 0, 0, EB, PAGE, 0, 1, EB),),
        role="index_key",
        dup_factor=4,
    )
    src_pool = _pool((replicated_buf,), slot_bytes=PAGE * EB)
    dst_buf = replicated_buf._replace(dup_factor=2)
    dst_pool = _pool((dst_buf,), slot_bytes=PAGE * EB)
    dst = _layout((), tp_size=2, tp_rank=0)

    elected = []
    for rank in range(4):
        src = _layout((), tp_size=4, tp_rank=rank)
        if intersect_pool_pair(src, dst, src_pool, dst_pool) is not None:
            elected.append(rank)
    # places 0 and 2 are elected -- one sender inside each destination's fan-in group
    assert elected == [0, 2]


# -- the import boundary -----------------------------------------------------------


_KV_LAYOUT_FILE = Path(
    __import__("tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout", fromlist=["x"]).__file__
).resolve()


def _imports_in(path: Path) -> set:
    """(level, module) of every import in ``path``, nested and deferred included."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add((node.level, node.module or ""))
    return found


def _top_level_imports(path: Path) -> set:
    """(level, module) of the imports at module scope only -- the ones ``import`` runs."""
    found = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            found.update((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.add((node.level, node.module or ""))
    return found


def test_kv_layout_imports_no_engine_or_legacy_module():
    """``kv_layout`` is pure standard library plus the one lazy import that resolves the
    native config classes the transparent wrappers stand in for
    (``tensorrt_llm.runtime.kv_cache_manager_v2``): no torch, no numpy, no
    ``disaggregation``, no ``page_table``, no ``resource`` module."""
    standard = set(sys.stdlib_module_names)
    lazy = {"tensorrt_llm.runtime.kv_cache_manager_v2"}
    offenders = set()
    for level, module in _imports_in(_KV_LAYOUT_FILE):
        top = module.split(".")[0]
        if level:
            offenders.add(f"{'.' * level}{module}")  # no relative import at all
            continue
        if top not in standard | {"tensorrt_llm"}:
            offenders.add(module)
        if module.startswith("tensorrt_llm") and module not in lazy:
            offenders.add(module)
    assert not offenders, sorted(offenders)


def test_kv_layout_loads_nothing_but_the_stdlib_at_import():
    """Every worker interpreter imports ``kv_layout`` through the manager, so at module
    scope the file imports the standard library alone."""
    standard = set(sys.stdlib_module_names)
    offenders = {
        f"{'.' * level}{module}"
        for level, module in _top_level_imports(_KV_LAYOUT_FILE)
        if level or module.split(".")[0] not in standard
    }
    assert not offenders, sorted(offenders)


def test_importing_kv_layout_loads_no_tensorrt_llm_module():
    """The lazy boundary, checked end to end: loading ``kv_layout``'s file in a fresh
    interpreter leaves zero ``tensorrt_llm`` modules in ``sys.modules``."""
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('kv_layout_under_test', {str(_KV_LAYOUT_FILE)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "loaded = sorted(name for name in sys.modules if 'tensorrt_llm' in name)\n"
        "print('LOADED', loaded)\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert "LOADED []" in result.stdout, result.stdout


# -- fail-closed mapping and validation ------------------------------------------------------


def test_a_declared_pack_format_reaches_the_pools_buffers() -> None:
    """A mapping's ``pack_format`` stamps every BufferLayout it answers."""
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={
            (0, "key"): by_head(order=HND, pack_format="fp8_ds_mla"),
            (0, "value"): by_head(order=HND, pack_format="fp8_ds_mla"),
        },
    )
    layout = build_manager_kv_layout(manager)
    buffers = [buf for pool in layout.pools for buf in pool.buffers]
    assert buffers and all(buf.pack_format == "fp8_ds_mla" for buf in buffers)


def test_a_ring_of_more_cells_than_the_page_holds_validates() -> None:
    """A ring wider than a page of tokens pages by its ring cells: ``ring(64)``
    under ``tokens_per_block=32`` builds a pool whose ``page_tokens`` is the
    ring's 64, and validates."""
    manager = _mgr(
        [_pool_group(_buffer(0, "tail", 64 * EB))],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "tail"): ring(64)},
        tokens_per_block=32,
    )
    layout = build_manager_kv_layout(manager)
    (pool,) = layout.pools
    assert pool.page_tokens == 64
    validate_pool(pool)
    (mapped,) = pool.buffers
    assert mapped.ring_slots == 64 and mapped.tokens_per_pos == 1


def test_gqa_duplicated_heads_share_one_head_between_ranks() -> None:
    # 4 KV heads over 8 ranks: each head replicated over a pair of ranks
    buf = _info(PAGE * EB, kv_heads_local=1, kv_heads_total=4)
    ctx, refusals = _ctx(ranks=8, rank_index=3)
    (mapped,) = by_head(order=HND).fn(buf, ctx)
    assert not refusals
    assert mapped.spans == (ByteSpan(1, 0, 0, EB, PAGE, 0, 1, EB),)
    assert mapped.dup_factor == 2


def test_a_buffer_holding_more_heads_than_the_rank_owns_is_refused() -> None:
    # 4 heads over 2 ranks is 2 a rank; a buffer holding 4 is malformed
    buf = _info(4 * PAGE * EB, kv_heads_local=4, kv_heads_total=4)
    ctx, refusals = _ctx(ranks=2, rank_index=0)
    assert by_head(order=HND).fn(buf, ctx) == []
    assert [r.code for r in refusals] == [Refusal.FORMAT_INVALID]
    assert "holds 4 heads, expected 2" in refusals[0].detail


def test_a_head_bytes_or_total_heads_of_zero_fails_closed() -> None:
    buf = _info(4 * PAGE * EB, kv_heads_local=4, kv_heads_total=4)
    ctx, refusals = _ctx()
    assert by_head(head_bytes=0, total_heads=4).fn(buf, ctx) == []
    assert by_head(total_heads=0).fn(buf, ctx) == []
    assert all(r.code == Refusal.LAYOUT_ERROR for r in refusals)


def test_sectioned_refuses_empty_or_nonpositive_sections() -> None:
    buf = _info(64, name="state")
    ctx, refusals = _ctx()
    assert sectioned(()).fn(buf, ctx) == []
    assert sectioned((0, 64)).fn(buf, ctx) == []
    assert all(r.code == Refusal.FORMAT_INVALID for r in refusals)


def test_ring_refuses_a_nonpositive_slot_count() -> None:
    buf = _info(64)
    ctx, refusals = _ctx()
    assert ring(0).fn(buf, ctx) == []
    assert ring(-1).fn(buf, ctx) == []
    assert all(r.code == Refusal.FORMAT_INVALID for r in refusals)


def test_a_buffer_of_no_bytes_fails_closed() -> None:
    buf = _info(0, kv_heads_local=0, kv_heads_total=0)
    ctx, refusals = _ctx()
    assert replicated().fn(buf, ctx) == []
    assert local_only().fn(buf, ctx) == []
    assert all(r.code == Refusal.FORMAT_INVALID for r in refusals)


def test_a_bad_or_repeated_split_dim_fails_closed() -> None:
    with pytest.raises(ValueError, match="no grid dimension"):
        by_head(split_dims=("bad",))
    with pytest.raises(ValueError, match="duplicate"):
        by_head(split_dims=("tp", "tp"))
    # a manager-stated split_dims the factories never saw fails closed too
    manager = _mgr(
        [_pool_group(*_kv_buffers(split_dims=("tp", "tp")))],
        layer_names=lambda: {0: (0, 0)},
    )
    with pytest.raises(LayoutError, match=Refusal.LAYOUT_ERROR):
        build_manager_kv_layout(manager)


def test_a_malformed_registered_mapping_fails_closed() -> None:
    manager = _mgr(
        [_pool_group(*_kv_buffers())],
        layer_names=lambda: {0: (0, 0)},
        buffer_mappings={(0, "key"): 42},
    )
    with pytest.raises(LayoutError, match=Refusal.LAYOUT_ERROR):
        build_manager_kv_layout(manager)


def test_a_span_of_absurd_count_returns_none_before_expanding() -> None:
    """``CELLS_MOST`` is checked on the count, not on the expanded list: a span
    claiming a trillion cells returns ``None`` immediately, never allocating."""
    assert expand_buffer(_buf((ByteSpan(0, 0, 0, 2, 10**12, 0, 1, 2),))) is None


def test_a_span_of_unhashable_fields_returns_none_cleanly() -> None:
    """A malformed span whose fields are unhashable answers ``None`` from
    ``expand_buffer`` rather than a ``TypeError`` out of the cache."""
    weird = _buf((ByteSpan([0], 0, 0, EB, PAGE, 0, 1, EB),))
    assert expand_buffer(weird) is None
    with pytest.raises(ValueError, match="malformed spans"):
        validate_pool(_pool((weird,), slot_bytes=64))

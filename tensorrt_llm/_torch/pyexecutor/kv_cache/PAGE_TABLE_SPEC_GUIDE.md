<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Cache Layout Guide

## What it is

Every `KVCacheManagerV2` states, through `kv_layout(place=, part=)`, what disaggregated transfer
and KV cache sharing need to know about its pages that its runtime config and storage do not. The
result is a `KVLayout` (`pyexecutor/kv_cache/kv_layout.py`): the single source of truth for both
consumers — the pools' tokens per block and slot bytes, the layer groups' windows and layer ids,
this rank's place in its grids, and the roles a receiver rebuilds rather than receives
(`derived_roles`).

Each buffer of each pool stands as a `BufferLayout`: a list of `ByteSpan`s mapping logical
`(channel, pos)` coordinates onto page bytes — for example one span per local KV head — so any two
layouts intersect byte-for-byte through `intersect_pool_pair` in `kv_layout.py`. Layouts are
validated fail-closed: anything a manager cannot state refuses the layout with a `LayoutError`
rather than guessing.

## How a manager declares it

A buffer says how its bytes lay out through the `mapping=` declared right where it is defined:
`BufferConfig(role=..., size=..., mapping=by_head(...))`. `kv_layout.py` exports
`BufferConfig`/`AttentionLayerConfig`/`SsmLayerConfig`/`RegionBuffer` stand-ins for each native
config class — identical to construct and to `isinstance`, no C++ change — that record the
`BufferMapping` into the manager's `_buffer_mappings`, keyed `(internal layer id, role)`, while
`__init__` holds `collect_buffer_mappings()`. `_remove_zero_size_buffers` calls
`renumber_buffer_mappings(retained_layer_ids)` beside the region layout's own renumbering, so a
layer that survives compaction keeps its mapping at its new internal id.

A `BufferMapping` is the `fn(buf, ctx)` answering `BufferLayout`s (or a `Refusal`) for that
buffer plus a few fields: `derived` (a receiver rebuilds it rather than receives it),
`local_only` (local scratch or replay state, never moved), `request_rebuilt` (rebuilt per
request — refused today), `pack_format` (a packed layout's own name, e.g. `"fp8_ds_mla"`,
`"csa2_packed"`, so element-identical but differently packed buffers never pair), `dtype` (the
element type its bytes hold), `split_dims` (the grid dimensions it shards over) and `is_state`
(recurrent state — `SsmLayerConfig` stamps it on every mapping it records). One-word factories
declare the common cases — `by_head(...)`, `sectioned(...)`, `replicated(...)`, `ring(...)`,
`local_only()`, `derived()` — each taking `dtype=`/`split_dims=`/`pack_format=` where the
buffer's own facts do not state them, and a bare `fn(buf, ctx)` is a mapping itself.

A buffer that declares no `mapping=` falls back to `default_map_buffer`, which splits K/V and
their block scales by head (a latent cache's one head held whole), replicates `index_key`, and
refuses every other role — so `MambaHybridCacheManagerV2` declares `sectioned(...)`/
`by_head(head_bytes=...)` on its recurrent states, `Fp4MlaV2CacheLayoutPolicy` `derived()`/
`ring(...)` on its packed roles and ring tail, and the sparse backends `replicated()` on their
index caches. `CSA2CacheManager` replicates everything in `csa2_packed` records.

The manager-level facts are the mapping flags themselves plus two small reads:
`kv_retention_margins` (a `bool` attribute — whether its windows may carry margins of draft
tokens, reuse backoff or replay captures beyond what attention reads; a layout of them is
refused) and `kv_layer_names()` (internal layer id -> `(global layer id, model layer)` — the
mixed-precision, virtual- and layout-appended layers' names alike under any pipeline split).
`paged_kv_arrangement(role)` is how an attention backend declares the order it writes a page's
elements in; a buffer layout that contradicts it is refused.

`Order` is the page's element order (`HND` heads-outer, `NHD` tokens-outer; `Arrangement` is its
alias, as the attention backends import it). Anything a factory does not state — a blocked,
stepped or padded layout, fields packed in one record, a swizzled one — a custom
`mapping=fn(buf, ctx)` emits as `ctx.buffer(ctx.span(...), ...)`: `ByteSpan`s of logical
`(channel, pos)` onto page bytes directly.

## The mapping

`kv_cache/kv_layout.py`'s `build_manager_kv_layout(manager, place=, part=)` reads a manager once
into its `KVLayout` — the pools' `BufferLayout`s and `PoolLayout`s, the layer groups'
`LayerGroupLayout`s, the derived roles — with no torch and no import of `disaggregation`; every
buffer's map comes from the `mapping=` it declared at registration, `default_map_buffer` where
it declared none. `RankInfo.from_kv_cache_manager` serializes it for the native transfer
handshake (`rank_info.kv_layout`); `validate_unified_peer`/`match_unified_pools`
(`disaggregation/native/universal_mapper.py`) match two ranks' pools and build the copy
segments a peer needs by intersecting their `ByteSpan`s byte-for-byte.

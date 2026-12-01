<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# czie Engram kernels: integration note

Source: cz-inference-engine 04989526:
- `recipes/deepseek_v41/kernels/engram.py` (gate "onepass");
- `kernels/engram_hash.py` (all-layer hash);
- `fast_ops.py:1027-1088` (UVA lookup);
- `model.py` Engram side stream (`begin()`, `_engram_side_begin`, `_engram_side_fork`, `engram()`).

Nothing here has run on a GPU.

## Layout difference

The two engines shard the Engram tables differently, which limits what can be ported.

| | czie | this target |
|---|---|---|
| Table shard | rows: each rank holds a quarter of every head's rows, in pinned host chunks | heads: 6 heads per rank (`ShardedFp8MultiHeadEmbedding`, `shard_heads`), pinned host |
| Lookup | UVA gather, zero rows for other ranks' rows | UVA gather of owned heads only (`_engram_lookup_kernel`, half the SMs on the Engram stream) |
| Collective | ONE BF16 all-reduce of both layers' rows, `[n_engram, T, C, D]`, at `begin()` | `allgather(dim=-1)` per layer (modeling.py:406-421) |
| WKV | FP8 linear per layer on a dedicated side stream, joined right before the gate | `EngramFp8Projection` MXFP8 `[25600, 6144]`, precomputed on the Engram stream (`_precompute_engram_kv`, `_engram_projection_schedule`) |
| Hash ids | global row ids (per-head offsets added in the hash) | bucket-local ids per layer (offsets added in the lookup) |

Ported: only the pieces independent of the table layout, the gate and the hash.

## Files and entry points

| File | Entry point | Replaces | Class |
|---|---|---|---|
| `engram_gate.py` | `engram_gate_onepass(hidden [T,HC,D] BF16, kv [T,(HC+1)D] BF16, q_w, k_w, eps, add_residual=True)` -> `[T,HC,D]` or None | `modules.engram.engram_gate` at modeling.py:548-556 | reordered vs torch; vs this target's kernel: reordered + approximation (see below) |
| `engram_hash.py` | `decode_hash_all_layers(ids, pos, row_map, token_mask, lookup, history, multipliers [L,NG], moduli, out [L,T_out,(NG-1)H], num_tokens, pad, dead, aliased_rows)` | the per-layer `_decode_hash_kernel` loop in `EngramHashProvider._compute_decode_hashes` (modules/engram/engram.py:796-819) | **exact** (integer math; bitwise each layer's launch, including the history write) |

## Gate

This target's `_engram_gate_kernel` already uses czie's onepass design: one program per
(token, stream), three D-sums in registers, gate and residual add in the same launch.

The port differs in two ways:
- **Elementwise rounding.** czie follows torch's CUDA kernels: `mean = sum * fl32(1/D)`, libdevice
  `rsqrt` / `exp`, `sqrt_rn`, `div_rn`, FMA contraction off. This target's kernel uses
  `sum / D`, approximate `tl.rsqrt` and `tl.sigmoid`.
- **Warps.** czie runs 16 warps at BLOCK 8192; this target runs 8, so the `tl.sum` tree differs.

Expect the same speed within noise. Switch only if a graph replay at the served batch sizes says
otherwise. The precomputed `q_w * k_w` product (`norm_weight_product`) is used only on GB300 (SM103)
here, so it is not mirrored.

The swap at modeling.py:548:

```python
        from .ops.engram.engram_gate import engram_gate_onepass
        output = engram_gate_onepass(hidden_states, kv, self.query_norm_weight, self.key_norm_weight,
                                     self.norm_eps, add_residual=add_residual)
        if output is None:
            output = engram_gate(hidden_states, kv, ...)          # current call, unchanged
```

## Hash

`EngramHashProvider` lives in shared code (`modules/engram/engram.py`) and is constructed at
`_v4.py:3300`. To use the one-launch kernel without editing shared files, give the target a
provider subclass that overrides the loop at engram.py:796-819. Leave everything else in
`_compute_decode_hashes` as is: row reservation, the aliased-rows scatter, and the shape-keyed
`cached` store.

```python
        stacked = cached_stacked.get(shape_key)   # [L, T_out, num_heads] int64, allocated once per shape
        if stacked is None:
            stacked = torch.empty((len(layer_ids), num_output_tokens, num_heads), dtype=torch.long, device=dev)
            cached = dict(zip(layer_ids, stacked.unbind(0)))   # contiguous per-layer views
        decode_hash_all_layers(input_ids, position_ids, row_map, token_mask, self._lookup_table, self._history,
                               self._stacked_multipliers,              # torch.stack([...]) once, on device
                               [self._moduli_ints[l] for l in layer_ids], stacked,
                               num_tokens, self._pad_id, self._DEAD, aliased_rows)
```

This saves `len(engram_layer_ids) - 1` launches per decode step, about 2 us each in a graph.

## Not ported

- **Row-sharded tables + one all-reduce for both layers (czie idea 422 / 423).** This target is
  head-sharded, so the equivalent is ONE `allgather(dim=-1)` of both layers' lookups. Concatenate
  `[n_engram, T, 6, D]` on the Engram stream at the step's start, then split per layer at the
  consumer. It is a model change in `DeepseekV41Engram._combine_embeddings` / `precompute`, not a
  kernel. It saves one collective per decode step.
- **czie's UVA gather (`engram_lookup_uva_into`).** This target's `_engram_lookup_kernel` already
  reads pinned memory through UVA with a capped grid. czie's one-program-per-(token, column)
  variant has no advantage at this layout.
- **The Engram side stream for the WKV linear.** This target's precompute schedule
  (`_precompute_engram_kv`) already runs the projection off the main stream.
- **czie's two-launch "triton" gate (torch reductions, bitwise torch).** A reference tool only.

## Tests

`tests/unittest/.../test_modeling_v2_dsv41_czie_engram_prefetch.py` (SM120-skipped):
- the gate vs the torch reference and this target's `engram_gate`, with and without the residual;
- the hash bitwise vs per-layer `_decode_hash_kernel` launches: plain, masked and aliased rows,
  padded output rows; outputs and history.

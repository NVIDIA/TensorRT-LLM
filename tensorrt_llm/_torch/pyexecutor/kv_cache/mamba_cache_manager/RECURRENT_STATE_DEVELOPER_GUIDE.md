<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Recurrent State Developer Guide

Some model layers carry state from one step to the next instead of a KV cache: Mamba2
(Nemotron-H), GDN (Qwen3-Next, Qwen3.5, Qwen4Exp), KDA (Kimi K3, GLM5Next) and GDP (Nemotron
Shortcut). This guide describes the contract between shared runtime code and such a model family:
what the model class declares, how the declaration is found, and what the family provides once a
cache manager exists.

Code: `tensorrt_llm/_torch/recurrent_state_spec.py` (the declaration),
`tensorrt_llm/_torch/models/modeling_utils.py` (the model-class hooks and the `resolve_*` entries
that find them), `tensorrt_llm/_torch/model_config.py` (`ModelConfig.get_recurrent_state_spec`,
`ModelConfig.declares_recurrent_state`), `common.py` in this directory (`MambaState`,
`MambaBaseGeometry`, `MambaStateLayout`, `resolve_mamba_base_geometry`,
`resolve_mamba_layer_masks`, `resolve_mamba_state_layout`), `mamba_cache_manager_v2.py` (the shared
hybrid manager), `pyexecutor/_util.py` (`get_kv_cache_manager_cls`, `_create_kv_cache_manager`),
and the family modules under `tensorrt_llm/_torch/modules/`.

## The contract

| Face | What it is | Owner |
|---|---|---|
| Declaration | The kind of every layer and, for a recurrent layer, its planes of base state: role, shape, dtype and how ranks split it. Plain data that depends on the configuration alone | The model class |
| Cache manager | The buffers of base state it allocates, the geometry resolved for one rank (`MambaStateLayout`) and its public methods | The V2 manager of the family |
| State | The family's algorithm over state slots (`MambaState`) and the memory it needs beyond the base state | The family module |

The declaration and the cache manager are built from the same configuration, so the buffers a
cache allocates agree with the declaration;
`tests/unittest/_torch/pyexecutor/kv_cache/test_recurrent_state_spec.py` holds the two together.

Not unified, and not part of the contract: mixers and kernels, how a family recovers after a
rejected draft, the layout of replay buffers, and the contents of per-step metadata.

## Where shared code gets its answers

The declaration says, before a cache manager exists, which layers carry recurrent state and what
the geometry of their base state is: shapes, dtypes and the split across ranks. Shared code reads
it for these questions:

| Question | Reader |
|---|---|
| Cached declaration on a `ModelConfig` | `ModelConfig.get_recurrent_state_spec` and `get_model_config_recurrent_state_spec` prefer a declaration from `modeling_v2_target.get_recurrent_state_spec`. Otherwise they use the registered architecture class or the Modeling V2 `@recurrent_state_specs` registry, applying `modeling_v2_target.transform_recurrent_state_spec` if defined |
| Cache invalidation | `_recurrent_spec_cache_fingerprint` tracks the target, the resolved state and dtype providers for the outer and nested configs, the SSM cache dtype, the stochastic rounding flag and the fields read by the declaration. Replacing either config object also invalidates the cache |
| Single-rank V2 base geometry and pre-allocation layout | `resolve_mamba_base_geometry`, `resolve_mamba_layer_masks`, and `resolve_mamba_state_layout` (`mamba_cache_manager/common.py`) |
| Legacy cache parameters (V1 managers, compatibility) | `extract_mamba_kv_cache_params` (`pyexecutor/config_utils.py`), which reuses `ModelConfig.get_recurrent_state_spec()` when given a `ModelConfig`; see "Single-rank geometry and cache parameters of a declaration" below |
| Number of attention layers and of recurrent layers | `ModelConfig.get_num_attention_layers` and `ModelConfig.get_num_mamba_layers` |
| Whether the model is a recurrent architecture | `ModelConfig.declares_recurrent_state` and `declares_recurrent_state` (`models/modeling_utils.py`), called in `pyexecutor/_util.py`, `model_loader.py`, `model_engine.py`, `py_executor_creator.py` and `tools/layer_wise_benchmarks/runner.py` |
| Which V2 manager class holds the state | `get_kv_cache_manager_cls`, which calls `resolve_recurrent_kv_cache_manager_cls`. It checks `modeling_v2_target.get_recurrent_kv_cache_manager_cls` first, then the registered model class, or `@recurrent_kv_cache_managers` when no built-in class is registered |
| How a recurrent manager is constructed | `_create_kv_cache_manager`; see "Construction" below |

The per-family predicates remain elsewhere in shared code, for example where the arguments of a
V1 hybrid manager are chosen ("Construction" below), and so do `isinstance` checks on the
recurrent manager classes. New shared code uses the declaration instead of adding to them. A
decision that depends on a built cache or on the loaded model is asked of that object instead; see
[What shared runtime code asks](#what-shared-runtime-code-asks).

## The declaration

| Type | Meaning |
|---|---|
| `RecurrentStateSpec` | One `LayerStateSpec` per target-model layer (the position is the layer index); `planes_for_role(role)` collects matching recurrent planes in layer order, and `with_plane_storage(role, *, per_shard_shape, dtype, encoding)` returns a copy with packed physical storage on matching recurrent planes |
| `LayerStateSpec` | The layer's `LayerKind`, its planes (for a recurrent layer), and `plane(role)` lookup |
| `LayerKind` | `ATTENTION` keeps a KV cache, `RECURRENT` carries state planes, `NONE` keeps neither (an MLP or MoE layer of Nemotron-H) |
| `StatePlaneSpec` | One plane: buffer role, physical storage `shape` of one slot before any split across ranks, `dtype`, `PlaneShard`, and optional `encoding` and `logical_shape` (`effective_logical_shape` falls back to `shape` when unpacked) |
| `PlaneShard` | The axis that the ranks sharing a request split evenly, and the sections along it that are each split on their own; no axis when every rank holds the plane whole |

The declared planes, with `inner = head_dim * num_heads` and `grouped = n_groups * state_size`:

| Plane | Shape of one slot | Split across ranks |
|---|---|---|
| SSM (`MambaRole.SSM_STATE`) | `[num_heads, head_dim, state_size]` | Axis 0 |
| Convolution (`MambaRole.CONV_STATE`) | `[inner + 2 * grouped, conv_kernel - 1]` | Axis 0, in three sections: `(inner, grouped, grouped)` for Mamba2, `(grouped, grouped, inner)` for GDN and KDA. Nemotron Shortcut declares the sections of `gdp_conv_section_widths` |
| Qwen4Exp PLE (`PLE_CONV_STATE`, `PLE_NGRAM_CONTEXT`), on the layer that runs PLE | `[hc_count * hidden_size, (ple_conv_kernel_size - 1) * ngram_size]` and `[ngram_size - 1]` | None |

Rules:

- **Base state only.** Replay history and other speculative buffers depend on the built model and
  the runtime environment, so they are declared as regions (`../REGIONS_DEVELOPER_GUIDE.md`), not
  here.
- **Storage, not algorithm.** A plane says what is stored: a role, a shape, a dtype and how ranks
  split it. What the numbers mean to the family is not declared, for example which convolution
  section holds which signal. The family's state code takes that from the model's configuration.
  The conversion to cache parameters and base-geometry resolution derive the common manager's group
  count from the total convolution width and SSM geometry (see "Single-rank geometry and cache
  parameters of a declaration"). A family's constructor keeps its semantic section boundaries when
  it allocates the convolution plane.
- **Target-model layers only.** Shared code appends the draft layers of one-model speculative
  decoding, which are attention layers.
- **A model, not a rank.** Shapes are whole. `StatePlaneSpec.local_shape(num_shards)` and
  `local_sections(num_shards)` give one rank's physical storage part, where `num_shards` is
  `mamba_effective_tp_size(mapping)`. A sharded axis that the ranks cannot split evenly is an
  error.
- **Packed target storage.** A model class (or a `modeling_v2` target) whose kernels pack a
  plane into a different physical shape (for example quantized int16 codes with inline fp32 row
  scales in an `int8` buffer) implements `get_recurrent_state_spec(pretrained_config, *,
  quant_config=None)` — or, for a `modeling_v2` target that avoids calling V1 model code,
  `transform_recurrent_state_spec(spec, pretrained_config, *, quant_config=None)` — and transforms
  the base declaration with `spec.with_plane_storage(...)`.
  `StatePlaneSpec.shape` and `local_shape` stay the real buffer geometry while
  `effective_logical_shape` retains the unpacked dimensions for group/section checks.
- **Dtypes follow the quantization config.** The SSM dtype comes from
  `quant_config.mamba_ssm_cache_dtype`, which `validate_and_set_mamba_ssm_cache_dtype` sets from
  the KV cache configuration while the model config is loaded. A reader that runs before that
  gets the family's default dtype, so it uses the layer kinds only.

  The loader and the cache parameter builder each resolve
  `get_recurrent_state_dtype(pretrained_config, requested_dtype, stochastic_rounding)`
  for their own config. The loader may see a composite checkpoint and the builder its text config.
  The hook returns a dtype or raises to reject the request. Returning `None` preserves an
  explicit request. For `auto` (`requested_dtype=None`), it defers to the checkpoint.
  The loader passes the selected dtype and rounding flag into plane construction before
  writing either setting back to the quantization config.

  A VLM forwards to the text model that declares its state. When the policy defers on
  `auto`, `resolve_text_recurrent_state_dtype` checks `mamba_ssm_cache_dtype` on the wrapper
  first and its selected text config second. It then tries the text model dtype before
  the wrapper dtype. Nemotron-H reads `llm_config`. Qwen and MiniCPM read `text_config`.
  These fallbacks apply only to the SSM cache.

  If the architecture has no dtype override, including when it inherits the base hook,
  `@recurrent_state_dtypes` in `routing.py` supplies the policy by checkpoint `model_type`.
  Only a missing or empty `model_type` permits a registered `architectures[0]` alias.
- **Architectures without state.** `get_recurrent_state_spec` returns `None` for an architecture
  that has no recurrent layers. A recurrent architecture whose configuration selects none
  returns a declaration without `RECURRENT` layers. It has no planes or geometry.

### Who declares, and how it is found

`get_recurrent_state_spec(pretrained_config, *, quant_config=None)` is a staticmethod of the model
class; `DecoderModelForCausalLM` returns `None`. The five family classes implement it by converting
the result of their geometry function (`recurrent_state_spec_from_mamba_params`).

A VLM wrapper forwards to the class of its language model and passes on the config that its
`__init__` builds that language model from. The declaration read from the composite config before
construction then equals the one read from the built model's config, which the wrapper accepts as
well.

| Wrapper | Forwards to | Config passed on |
|---|---|---|
| `NemotronHMultimodalModel` | `NemotronHForCausalLM` | `llm_config` |
| `_Qwen3_5VLModel` (Qwen3.5 VL, dense and MoE) | `Qwen3NextForCausalLM` | `text_config` |
| `MiniCPMV4_6Model` | The class registered for `text_config.architectures[0]` | `text_config` |
| `Qwen4ExpForConditionalGeneration` | `Qwen4ExpForCausalLM` | `text_config` |
| `KimiK3ForConditionalGeneration` | `KimiLinearForCausalLM` | `text_config` |
| `Glm5NextVLM` | `Glm5NextForCausalLM` | The composite config, unchanged |

`resolve_model_class(pretrained_config)` returns the class registered for
`pretrained_config.architectures[0]`, or `None`. `resolve_recurrent_state_spec(pretrained_config,
...)` asks that class for its declaration, or the Modeling V2 `@recurrent_state_specs` routing
registry when no built-in class is registered. When a reader holds a `ModelConfig` (or config stub)
and asks through `ModelConfig.get_recurrent_state_spec()` /
`get_model_config_recurrent_state_spec()`, a `modeling_v2_target` that overrides
`get_recurrent_state_spec` to return a non-`None` declaration wins; if the target leaves the hook
unimplemented (inheriting `DecoderModelForCausalLM`'s `None`), resolution falls back to
`resolve_recurrent_state_spec(...)` (the registered architecture class, or the Modeling V2
`@recurrent_state_specs` registry when no built-in class is registered). Only when neither the
target hook nor that fallback provides a declaration does an architecture stay outside
`RecurrentStateSpec`: its pre-construction readers see `None` / `False`, and the target provides
its cache manager class through `RuntimeHooks.kv_cache_manager_cls`.

A `modeling_v2` family without a built-in model class has no class registered for the name. Its
`routing.py` declares the state in a function decorated with `@recurrent_state_specs(...)`, which
takes the same arguments as the classmethod. A function decorated with
`@recurrent_kv_cache_managers(...)` declares its V2 manager beside the state. The
corresponding Modeling V2 selectors provide both declarations before a target is constructed;
the shared resolvers ask them when no built-in class is registered (Nemotron Shortcut).

The entry returns `None` for a recurrent model in three situations:

1. **The config names no architecture.** `load_pretrained_config` names the composite config and
   the text config of a Kimi K3 or Qwen4Exp checkpoint, so the text config that the built wrapper
   leaves on `model_config` leads to its class. Configs that `tools/layer_wise_benchmarks` and
   `bench/tuning` load on their own take the name from the checkpoint. A config built by hand, as
   in a unit-test fixture, has to carry the name.
2. **The name is neither registered nor declared by a Modeling V2 family**, for example a name
   the loader rewrites before it resolves the class.
3. **The registered class is a wrapper without the hook.** None in the tree; a new wrapper around a
   recurrent language model adds the forwarding.

What a reader does then:

| Reader | Without a recurrent-state declaration |
|---|---|
| `extract_mamba_kv_cache_params` | Raises `ValueError` |
| `get_kv_cache_manager_cls` | Raises `ValueError` when only one of `get_recurrent_state_spec` and `get_recurrent_kv_cache_manager_cls` is declared; otherwise routes as a model without recurrent state |
| `_create_kv_cache_manager` | Builds the manager class through the branches of a model without recurrent state |
| The layer counts and the "is it a recurrent architecture" readers | Answer as for a model without recurrent state |

### Single-rank geometry and cache parameters of a declaration

`common.py` resolves single-rank base geometry from the declared `MambaRole.CONV_STATE` and
`MambaRole.SSM_STATE` planes once via `StatePlaneSpec.local_shape` and `local_sections`:

- `resolve_mamba_base_geometry(spec, mapping, conv_state_layout=..., is_disagg=...)` returns
  `MambaBaseGeometry` (local conv/SSM shapes, conv section dims, dtypes, `global_n_groups`,
  `n_groups_per_rank`, `conv_state_layout`, `ssm_state_encoding`, and `conv_bytes` / `ssm_bytes` /
  `base_state_bytes_per_layer`). V2 cost estimation and family replay estimators read base geometry
  directly from `RecurrentStateSpec` through this path without converting through
  `MambaKVCacheParams`.
- `resolve_mamba_layer_masks(spec, spec_config=..., ...)` builds the `(mamba_layer_mask,
  full_attention_layer_mask)` pair for one manager directly from `spec` (sharing
  `build_mamba_layer_masks` with `MambaKVCacheParams.get_layer_masks`).
- `resolve_mamba_state_layout(spec, mapping, ...)` builds the pre-allocation `MambaStateLayout`
  for `MambaHybridCacheManagerV2`.
- Additional model-specific base planes (such as Qwen4Exp's `PLE_CONV_STATE` and
  `PLE_NGRAM_CONTEXT`, which live only on PLE layers and are unsharded) stay in their family
  manager (`modules/qwen4_exp/cache_manager.py`) rather than in `MambaStateLayout`.

For V1 hybrid managers and callers that still use `MambaKVCacheParams`,
`mamba_params_from_recurrent_state_spec` (`recurrent_state_spec.py`) derives it from a declaration,
and `extract_mamba_kv_cache_params` applies it to the declaration resolved from the config (or
reuses `ModelConfig.get_recurrent_state_spec()`). Both paths share the same limits on standard
base planes:

- Every recurrent layer declares the same convolution plane and the same SSM plane. Other planes,
  such as the PLE planes of Qwen4Exp, are not part of `MambaStateLayout` or `MambaKVCacheParams`.
- The two planes are the ones `recurrent_state_spec_from_mamba_params` declares, with either
  shared section order or explicit positive convolution section sizes. The total convolution
  width must equal `head_dim * num_heads + 2 * n_groups * state_size` for a nonnegative integer
  `n_groups`. For an explicit layout, this group count describes buffer geometry rather than
  the meaning of the family's sections; the constructor receives their boundaries separately.
  Widths or sharding that cannot be expressed raise `ValueError`. Reconstructing the same
  declaration passes the original explicit section sizes.
- A declaration without a recurrent layer has no geometry, and both paths raise `ValueError`.

## What a family provides

Everything lives in the family's model file and family module.

When a declaration reads a new config field, extend `_RECURRENT_SPEC_FINGERPRINT_FIELDS` in
`model_config.py` and cover any new nested config path in `_recurrent_spec_cache_fingerprint`.
Add a fixture to `test_recurrent_state_spec.py` that exercises the new dependency.

| Provided | Answers |
|---|---|
| `get_recurrent_state_spec` | Layer kinds and the geometry of the base state |
| `get_recurrent_state_dtype` or `@recurrent_state_dtypes` | Automatic SSM cache dtype and validation or coercion of explicit requests |
| `get_recurrent_kv_cache_manager_cls` | The V2 manager class of the family. A staticmethod of the model class; `DecoderModelForCausalLM` returns `None`, and a VLM wrapper forwards it as it forwards the declaration. A Modeling V2 family without a built-in class declares a manager selector beside its state selector. `get_kv_cache_manager_cls` returns this class on the V2 route. A model can replace the resolved class with a subclass through `RuntimeHooks.kv_cache_manager_cls` |
| `requires_kv_cache_manager_v2` | Whether V2 is the only route the model supports, which GLM5Next declares. Model loading and `get_kv_cache_manager_cls` then reject a setting that leads to a V1 manager |
| `allows_separate_draft_kv_cache` | Return `False` on the model class if MTP must share the target cache. `update_spec_config_from_model_config` honors a denial from either the target or the registered model. |
| `register_shared_mtp_kv_cache` | Register the family's `model_type` values in `routing.py`. `resolve_allows_separate_draft_kv_cache` also checks these values when the checkpoint omits `architectures`. |
| `validate_recurrent_transfer` | In disaggregated serving, `get_kv_cache_manager_cls` passes the backend and runtime to the family manager. Raise `ValueError` for unsupported routes, including Python NIXL if necessary. |
| `supports_kda_2fp4_replay` | Set this flag on managers that support packed KDA replay. `get_kv_cache_manager_cls` checks the flag and the presence of the option resolver. |
| `kda_2fp4_replay_options` | `_create_kv_cache_manager` calls this resolver before allocation. `KDAReplayHost` validates the model, speculative configuration and state layout, then returns the constructor options. |
| The V2 manager subclass of the family | Which manager implements the cache, and what its construction needs; see "Construction" below. Declare `supports_tree_spec_acceptance = True` only when the family's mixers accept branching tree verification, and declare `supported_host_drafter_modes` for host drafters promoted in `update_resources()` |
| `MambaState` and the region providers | The family's algorithm over state slots and the memory beyond the base state |
| `RuntimeHooks`, `get_preferred_kv_cache_manager_version`, `get_preferred_transceiver_runtime` | Unsupported combinations and model-level runtime facts |

### Construction

`_create_kv_cache_manager` builds the recurrent manager of every family in one branch, which it
enters when `get_model_config_recurrent_state_spec(_model_config)` returns a declaration. For V2
managers, the branch resolves `mamba_layer_mask` and `full_attention_layer_mask` with
`resolve_mamba_layer_masks`, builds `state_layout` (`MambaStateLayout`) with
`resolve_mamba_state_layout`, and passes `state_layout`, `layer_mask=full_attention_layer_mask`,
the shared KV-cache arguments, and `model_config`, `model`, and `sparse_attention_config` as
keyword arguments. `MambaHybridCacheManagerV2.__init__` also accepts `mamba_params`
(`MambaKVCacheParams`, mutually exclusive with `state_layout`) for existing tests and external
callers, routing it through the same plane-based layout resolver. `MambaHybridCacheManagerV2`
and every V2 family manager subclass have keyword-only constructors; each subclass resolves its own
attention geometry and family options inside `__init__`, stops family-specific arguments at the
child, and forwards `**pool_args` to `super().__init__`:

- **Attention geometry**: `MambaHybridCacheManagerV2` receives the config's plain attention KV
  geometry (`SELF`, `num_kv_heads`, `head_dim`). Families whose attention layers store an
  absorbed MLA latent cache (`KimiK3HybridCacheManager`, `Glm5NextCacheManager`) rewrite those
  to `SELFKONLY`, one head, and latent + RoPE width when `model_config` is given.
- **Model- and config-derived options**: convolution section layout (`conv_state_layout`) or
  explicit global section widths (`conv_section_widths`, Nemotron Shortcut), `pretrained_config`, `mamba_ssm_stochastic_rounding` (Nemotron), `gdn_fused_verify` and
  `gdn_mtp_replay` (GDN), `inforward_snapshot_min_main` and QSA config (Qwen4Exp),
  `kda_draft_records` and `kda_mtp_replay` (KDA), `index_state_dim` (GLM5Next), and
  model-specific target options read from `model_config` (such as Kimi K3.1 DSA / Rubin
  cache managers). `model` is `None` when a manager is built without one, as the manager of a
  separate draft cache is. Pre-allocation cost estimation (`_per_manager_cache_cost`) passes
  `model` to `get_cache_size_per_token` as well, so each family's estimate resolves
  model-dependent replay modes (`gdn_mtp_replay`, `kda_mtp_replay`) the same way its `__init__`
  does.

A manager that lays out the attention layers of an NVFP4 MLA model together with the recurrent
state lists `Fp4MlaLayoutHooks` in its bases (see `../REGIONS_DEVELOPER_GUIDE.md`), as Kimi K3's
does. `get_kv_cache_manager_cls` rejects such a model for a family whose manager does not.

The manager class and the family of the config can differ: with QSA, `get_kv_cache_manager_cls`
selects `Qwen4ExpHybridCacheManager` for a model that is not Qwen4Exp, so its `__init__` checks
the config before enabling QSA or reading `inforward_snapshot_min_main`.

The branch raises `ValueError` when the model declares no recurrent layer, and when the manager
class does not declare that it keeps recurrent state (`keeps_recurrent_state`, below).

A V1 hybrid manager (`CppMambaHybridCacheManager`, `MixedMambaHybridCacheManager`) takes the same
shared arguments; its family arguments come from `legacy_recurrent_manager_arguments` in
`mamba_cache_manager/legacy.py`, which decides by family predicate.

`tools/layer_wise_benchmarks/runner.py` constructs cache managers in branches of its own, chosen
by family predicates; its V2 branches pass `state_layout` resolved from
`model_config.get_recurrent_state_spec()`.

A model can also replace the resolved class with a `MambaHybridCacheManagerV2` subclass through
`RuntimeHooks.kv_cache_manager_cls` while its model class declares no recurrent state.
`_create_kv_cache_manager` then builds the subclass in its MLA or attention-only branch, as
`cls(kv_cache_config, kv_cache_type, num_layers=..., ...)`, so the subclass overrides `__init__`
and derives its recurrent layout and masks itself. It gets the keyword arguments of every V2
manager, `is_disagg` among them. The checks that shared code keys on the declaration or on the
family predicates do not see it: the beam-search rejection of the recurrent branch of
`_create_kv_cache_manager`, the beam-width check of `_validate_or_fallback_kv_cache_manager_v2`,
`_validate_v2_mamba_block_reuse_without_rebalance` and `_validate_and_adjust_mamba_snapshot_config`
(`model_loader.py`). The model refuses what its manager cannot serve itself, for example in its
route.

## After construction

`MambaHybridCacheManagerV2` allocates the base state. A family manager subclasses it and can hand
it a state object, a `MambaState`, which the manager then calls at these points:

| Hook | When | Use |
|---|---|---|
| `_initialize_spec_state()` | `MambaHybridCacheManagerV2.__init__`, before the pool is built | The family manager returns its `MambaState`. The shared manager returns `None`, and raises when speculative decoding is configured |
| `bind()` | `_setup_model_state()`, once the layout, the pools and the slot capacity are final | Take the views of the SSM and convolution state. The pool keeps owning them |
| `reset_slots()` | `prepare_resources()` and `add_dummy_requests()`, for the context requests of a batch | Reset the state those requests start from |
| `make_layer_cache()` | `mamba_layer_cache(layer_idx)`, when speculative decoding is configured | Build the `MambaLayerCache` a mixer reads for one layer. Without a state the manager returns the convolution and SSM views alone |
| `update(MambaAcceptanceBatch)` | `update_mamba_states()`, when a speculative worker reports the tokens it accepted (see "Speculative acceptance") | Apply the accepted tokens to the state |
| `intermediate_indices`, `intermediate_ssm`, `intermediate_conv` | Read through the manager's `intermediate_state_indices`, `intermediate_ssm_states` and `intermediate_conv_states` | The intermediate views that mixers pass to their kernels; `None` when the state keeps none |
| `shutdown()` | The manager's `shutdown()` | Release what the state holds |

A state that keeps replay buffers has further hooks. `../REGIONS_DEVELOPER_GUIDE.md` describes how
those buffers are laid out, bound and reset.

The manager itself answers the rest:

| Hook | When | Use |
|---|---|---|
| `get_disagg_role_mapper_kinds()`, `get_disagg_role_layouts()` | Disaggregated transfer | How each state role is resharded across ranks: convolution sections shard independently, SSM state shards by head |
| `get_disagg_ignored_roles()` | Disaggregated transfer | The buffers the receiving worker rebuilds, replay buffers among them |
| `get_disagg_global_layer_ids()`, `get_disagg_pool_view_partition()` | Disaggregated transfer | The transfer IDs of a layer group's layers, and which layers of one pool form separate transfer views |
| `on_state_transfer_complete(request_ids)` | `PyExecutor`, after a disaggregated transfer completes with speculative decoding enabled | A family manager rebuilds what was not transferred; Kimi K3 and GLM5Next seed their replay slots |
| `_state_anchor_role` | Construction, when the pools and the slot capacity are laid out | The buffer role through which the manager reads its state slots: their layer group, page index scale and count. Every recurrent layer declares it in `_get_recurrent_buffer_configs`. The default is `MambaRole.SSM_STATE` |

### What shared runtime code asks

The executor, the decoder runner, the KV connector setup and the KV cache creator ask the owner of
a fact. For the facts below they do not check for a recurrent manager class:

| Hook | When | Use |
|---|---|---|
| `has_state_layers(manager)` in `pyexecutor/connectors/kv_cache_layout.py` | `PyExecutor`, when a KV connector is configured on a V2 cache | Whether the layout has an `SsmLayerConfig` layer. A connector has nothing to transfer for such a layer, so the setup is rejected |
| `is_local_recurrent_layer(local_layer_idx)` | FP4 MLA, when selecting FP4 and FP8 layers and reading their buffers | Whether a V2 layer on this rank stores recurrent state and must be left out of the attention cache |
| `recurrent_sequence_capacity` | GEN preemption, when checking the target and draft pools | The scheduler's limit on active and paused requests across pipeline stages. An attention-only rank of a hybrid model reports this limit even with no local recurrent slots. `None` means there is no separate limit |
| `prepare_expect_snapshot_points(requests)` | `PyExecutor`, before it schedules the active requests | Fill `LlmRequest.expect_snapshot_points`. The hybrid managers set the snapshot points; `MambaHybridCacheManagerV2` also aligns them to the attention layout and, with block reuse, adds branch-snapshot and waiter points |
| `keeps_recurrent_state` / `cache_keeps_recurrent_state(manager)` | Step metadata, decoder warmup, the CUDA-graph runner's final-context promotion, the TRTLLM backend's MLA latent-cache append when a caller skips generation RoPE (`skip_mla_rope_generation`, set only by the attention unit tests), the cache managers' constructors, the KV cache creator, the executor's resource factory and `KvCacheTransceiverV2` (`_resolve_pipelined_transfer`) | Class attribute on `BaseResourceManager` (`False`), overridden to `True` on the `MambaHybridCacheManager` mixin (and so on every hybrid manager) and on the V1 `MambaCacheManager` and `PythonMambaCacheManager`: the cache is that of a recurrent model. The manager answers for the model and not for its rank, so the manager of a rank that holds no recurrent layer still answers `True`. The next two sections say what step metadata and warmup decide with it. The CUDA-graph runner keeps a final one-token context of such a cache out of decode graphs. Only the context forward sets up its state. A cache manager's constructor turns a positive speculative recompute tail into a full re-prefill for such a cache (in V1 a partial rewind would apply reused tokens to the conv/SSM state twice; in V2 the hybrid snapshot/commit protocol is unvalidated with a partial tail); the TRTLLM backend's `skip_mla_rope_generation` branch appends the MLA latent cache on the graph-safe path for it. `create_py_executor_resources` passes such a cache to `create_kv_cache_transceiver` a second time, as `mamba_cache_manager`: the creation rejects the hybrid managers it cannot serve by that argument, and the C++ transceiver takes the recurrent layers of the rank from it. `KvCacheTransceiverV2._resolve_pipelined_transfer` reads `cache_keeps_recurrent_state()` so pipelined transfer is rejected consistently across pipeline stages |
| `is_context_only_cache` | Decoder warmup, dummy requests and the executor | `True` when the cache omits generation-only state, so its worker runs context requests only: the KDA draft-verification buffers, or the FP4 MLA V scales and packed V. The KDA and FP4 MLA managers report their own flags. A CSA2 cache pruned for a context worker reports `context_swa_layer_limit` instead |
| `get_request_state_slot(request_id, layer_group_id)` | `KvCacheTransceiverV2`, when describing a request's local `CacheKind.STATE` group | Implemented on `KVCacheManagerV2` from the active V2 cache's SSM base block for the requested life-cycle layer group; returns `None` when the request is unknown or suspended, or the group holds no SSM state slot |
| `resets_recurrent_state_in_context` on the causal LM | The CUDA-graph runner, before it promotes a one-token context request into a decode graph | A class flag, `True` when only the context forward resets the state of a fresh slot. The runner also refuses the promotion for a cache that reports `keeps_recurrent_state`, with or without the flag. It also reads `has_ple` from the decoder, which is how Qwen4-exp reports active PLE |
| `describes_own_target_layers`, `appended_draft_layers_use_target_kv_factor` | The KV cache creator, when it places the layers of a DFlash or standalone DSpark drafter in the target's cache | Class attributes of the V2 manager, `False` on `KVCacheManagerV2` and `True` on `MambaHybridCacheManagerV2` (`CSA2CacheManager` also sets `describes_own_target_layers = True`). A manager that describes its own target layers is given the drafter's layer specs alone, and the token estimate does not take its group count from the combined layout. Where appended draft layers take the target's `kv_factor`, a target and a drafter of which only one stores K alone keep separate caches |
| `chunks_at_snapshot_points` | `create_py_executor`, once it has built the KV cache manager | `True` when contexts need FORCE_CHUNK so that block reuse can save the recurrent state at their snapshot points; `MambaHybridCacheManagerV2` answers it with block reuse, outside a draft pool. A model whose class declares recurrent state is forced before the manager is built. A manager a model declares while its class declares no recurrent state gets the forced chunking from this answer, though `_validate_and_adjust_mamba_snapshot_config` does not see it |

`prepare_expect_snapshot_points` and `on_state_transfer_complete` are steps of
`BaseResourceManager`, which does nothing in either, and `is_context_only_cache` and
`keeps_recurrent_state` are `False` there.
Such a default goes there and not on a KV cache manager base: `MambaHybridCacheManagerV2` derives
from `KVCacheManagerV2` before the `MambaHybridCacheManager` mixin, so a default on the KV base
would shadow the mixin's implementation. The executor calls both steps on the primary KV cache
manager only. The creator reads its two declarations from the manager class, before a manager
exists, so they are class attributes on `KVCacheManagerV2` beside `hosts_unified_draft_layers`.
`get_request_state_slot` is V2-only and sits on `KVCacheManagerV2`.

`PyExecutor` still checks the manager class on V1 caches: the connector setup (which has no layout
to ask), `_schedule` (which filters context requests by capacity for `MixedMambaHybridCacheManager`
when a transceiver is present), and `validate_sleep_tags` (which rejects mixed V1/V2 sleep).

### Per-step metadata

The step metadata of the recurrent layers is a `Mamba2Metadata` or a subclass of it, kept on
`AttentionMetadata.mamba_metadata`.

| Step | Where | What happens |
|---|---|---|
| Declare the class | `mamba_metadata_cls`, on the model or on the cache manager | The V1 managers serve several families and declare none, so every recurrent model declares its class, as a class attribute or a property. A VLM wrapper forwards the declaration of its language model |
| Resolve it | `resolve_mamba_metadata_cls(model, kv_cache_manager)` in `pyexecutor/engine/runners/decoder/metadata.py` | The model's class, else the manager's, else `Mamba2Metadata`. Warmup resolves through the same function |
| Hand it to attention | `DecoderMetadata.setup_attention` | Writes the resolved class to `AttentionMetadata.mamba_metadata_cls` for every model. For a cache that keeps recurrent state it also copies `chunk_size` from the configuration to `mamba_chunk_size` |
| Build and prepare | `AttentionMetadata._prepare_mamba_metadata`, from `prepare()` | With a cache that keeps recurrent state, the first call builds the object and every call runs its `prepare()`. With any other manager, or none, `mamba_metadata` is `False` |

Both read `keeps_recurrent_state`, which the manager class declares, and not the layout of the
rank. Under pipeline parallelism a rank can hold none of the recurrent layers; its hybrid manager
then has no state layer, and the metadata is still read there. The speculative worker runs on the
last pipeline rank whatever layers that rank holds. Its cache manager reads
`mamba_metadata.state_indices` when committing the base state, and GLM5Next's kpool attention
keeps its block tables on the metadata object.

### Per-step uploads

The V2 manager records request IDs, SSM slots and dummy flags in scheduled order.
When they match the previous step, the manager reuses the slot upload. The forward
tracks its own dummy mask because it can reorder requests or append CUDA graph
padding. With three requests padded to four, a steady step keeps the four-row
mask until the next forward needs different flags. Private replay slots have an
independent key because their pages can move while the SSM slots stay fixed.

A family can set `_skips_steady_state_index_upload = False` to run slot preparation
on every step. When removing a request's mapping, call `_forget_state_index`
even if the request might resume in the same slot. Moving a mapping outside
`_setup_state_indices` must also invalidate `_steady_state_index_key`.

The [copy plan](../../../../../docs/source/developer-guide/device-copy-plan.md)
can merge a copy only while the decoder forward has an open pack for graph replay.
Resource preparation and acceptance updates run outside that pack and issue their
copies eagerly, even if a plan lists those sites.

| Copy site | When it can merge | First possible reader |
|---|---|---|
| `RECURRENT_STATE_INDICES`, `RECURRENT_REGION_INDICES` | Eager during resource preparation | Context reset |
| `RECURRENT_SLOT_IDS`, `RECURRENT_SLOT_SEEDS` | Eager during resource updates | Slot reset, relocation or seed assignment |
| `KdaCopySite.DRAFT_ACCEPTANCE` | Eager during acceptance | Host-drafted replay bookkeeping |
| `RECURRENT_DUMMY_MASK` | A forward that changes the scheduled mask | Mixer or acceptance in forward order |
| `RECURRENT_METADATA_INDICES`, `RECURRENT_REPLAY_INDICES` | Forward metadata preparation | Decode alignment, slot pairing or replay work items |
| `RECURRENT_HAS_INITIAL_STATES`, `GdnCopySite.INFORWARD_SPLIT`, `KdaCopySite.SCHEDULE`, `KdaCopySite.SNAPSHOT` | Prefill in a replayed forward with an open pack | Prefill kernels or snapshot writes |

The engine, Kimi K3 VL and K3.1 share `KdaPrefillSchedule`. The K3.1 targets
use aligned indices for their own verify kernels. K3 VL and Rubin K3.1 use the
same snapshot plan builder, with K3 VL assigning its in-forward staging rows locally.

Leave early reads on the eager path or ensure each merged write lands before its first reader.
An unchanged upload can skip its barrier. Run with `TLLM_DEVICE_COPY_CHECK=1` to check the plan.

### Warmup and CUDA graphs

Decoder warmup and the CUDA-graph runner read these declarations:

| Declared on | Name | Read by | Use |
|---|---|---|---|
| The metadata class | `prefill_chunk_alignment` | `_run_mamba_hybrid_warmup`, on the class that `resolve_mamba_metadata_cls` returns | Set by a class whose prefill kernel compiles one variant for context lengths that are all multiples of this value and another for the rest; warmup then covers both. `None` on `Mamba2Metadata`, 16 on `KimiK3MambaMetadata` |
| The model's metadata class | `extra_warmup_shapes(num_tokens, max_total_draft_tokens)` | `_run_mamba_hybrid_warmup` | `Mamba2Metadata` returns no extra shapes. `GDNMambaMetadata` requests the GDN prefill specializations. Models that share only the cache manager keep the two base passes. Participating ranks propose the same ordered candidates and check each marked shape against the token budget together. |
| `Mamba2Metadata` | `force_initial_states_for_warmup()` | `_run_mamba_hybrid_warmup` | A context manager that switches on the warmup-only branches of `prepare()`: the kernel variants with initial states for Mamba2, the state-reset kernel for GDN. The readers read the flag on `Mamba2Metadata`, so it is called on that class and not on a subclass |
| A module of the model | `prewarm_decode_kernels(max_num_tokens, verify_batches)` | `_prewarm_model_decode_kernels` | Optional. Compiles the kernels that no warmup forward reaches with every variant, and returns how many it compiled |
| The V2 manager | `inforward_snapshot_rows` | The CUDA-graph runner, the V2 scheduler and `PyExecutor` | Staging rows per batch for snapshots taken inside the forward; 0 on `KVCacheManagerV2`. When it is positive, the runner warms the kernels of the split |
| The causal LM and its decoder | `resets_recurrent_state_in_context`, `has_ple` | The CUDA-graph runner | The runner also checks `cache_keeps_recurrent_state(manager)`. See [What shared runtime code asks](#what-shared-runtime-code-asks) |

Warmup reads `keeps_recurrent_state` in three places. Two are in `_warmup_scheduled`: a cache
that keeps recurrent state skips the general warmup, the context and mixed shapes of the attention
warmup, and the pre-population of the memory pool. The third is in `_run_mamba_hybrid_warmup`,
which runs for such a cache only and compiles the multi-sequence and initial-state kernel variants.
The source does not record why such a cache skips the general warmup.

## Speculative acceptance

A one-engine speculative worker verifies the draft tokens in the target forward, and that forward
writes state for every one of them. Once the worker knows how many tokens each request accepted,
the cache manager keeps the state written for the accepted tokens.

A main-tree worker does not look at the class of the manager. It raises one event on
`attn_metadata.kv_cache_manager`, `on_speculative_acceptance(acceptance, phase)`, which
`BaseResourceManager` answers by doing nothing. The record and the phases are defined in
`pyexecutor/resource_manager.py`.

| `SpeculativeAcceptance` | Meaning |
|---|---|
| `attn_metadata` | The metadata of the target forward. A hybrid manager takes the state slots from its `mamba_metadata.state_indices` |
| `num_accepted_tokens` | The accepted token counts of the whole batch, context requests first |
| `num_contexts`, `num_gens` | How the batch splits, read before the draft loop rewrites `attn_metadata` |
| `leaf_positions` | Dynamic tree only: a callable that returns each generation request's accepted position in the intermediate state. Only a manager that needs the positions calls it |

| `SpeculativeAcceptancePhase` | Commits | Answered by |
|---|---|---|
| `BASE_STATE` | The state the model declares | `MambaHybridCacheManager` (`common.py`), the base of the V1 and V2 hybrid managers: it calls `update_mamba_states()`. The V2 manager's ends in the family's `update(MambaAcceptanceBatch)`; the V1 managers promote the state themselves |
| `AUXILIARY_STATE` | State a manager keeps beside it | `_commit_auxiliary_speculative_state()`, which does nothing unless a family manager overrides it. `Qwen4ExpHybridCacheManager` commits the records that its PLE layer and the QSA indexers of the target's layers left on it during the target forward |

Which worker raises which phase when drafting:

| Worker | `BASE_STATE` | `AUXILIARY_STATE` |
|---|---|---|
| `MTPWorker` | Before the draft pass | Before the draft pass |
| `MTPEagleWorker`, `Eagle3OneModelWorker` | Before the draft pass | After the draft loop |
| `Eagle3OneModelDynamicTreeWorker` | Before the draft pass, without `leaf_positions` (`commits_recurrent_base_state = False`; rejected on recurrent targets) | After the draft loop |
| `MTPEagleDynamicTreeWorker` | Before the draft pass, with `leaf_positions` (`commits_recurrent_base_state = True`; branching trees require `supports_tree_spec_acceptance = True`) | Not raised |
| `DFlashWorker`, `DSparkWorker`, `SAWorker` | Before the draft pass (`commits_recurrent_base_state = True`) | Not raised |
| `PARDWorker`, `DraftTargetOneModelWorker`, `DSv4DSparkWorker`, `DSv41DSparkWorker` | Not raised (`commits_recurrent_base_state = False`; rejected on recurrent targets) | Not raised |

Each cache manager decides what to commit when a worker raises `AUXILIARY_STATE`.
If the worker skips this phase, the auxiliary state stays as verification wrote it.

Startup validation (`validate_recurrent_spec_config` in `ModelLoader._load_and_validate_config`,
`SpecDecOneEngineForCausalLM.__init__`, and
`MambaHybridCacheManager._validate_recurrent_spec_config`) rejects one-engine workers with
`commits_recurrent_base_state = False`, sibling-capable branching trees
(`dynamic_tree_max_topK > 1` with `max_total_draft_tokens > 1`) on families with
`supports_tree_spec_acceptance = False`, mismatched linear verification widths, unsupported host
drafters, and recurrent external draft models.

Rules:

- **The base state is committed before the draft pass.** A draft pass can read the target's state
  back, so it has to find the accepted one. An MTP draft layer that reads no recurrent state
  declares `promotes_target_state_beside`; `Eagle3OneModelWorker` then raises `BASE_STATE` on a
  second stream beside the draft loop and joins it before the step ends. The declaration is for a
  target that has recurrent state.
- **`BASE_STATE` needs a generation request.** A batch of context requests raises only the
  auxiliary phase, so a worker that raises no auxiliary phase sends no event for it.
- **Steps without drafts.** After sampling, `skip_drafting()` raises only `BASE_STATE`, and only
  for a batch with generation requests whose cache sets `commits_every_generation_step` to true.
  The default on `BaseResourceManager` is false. KDA MTP replay and variable-width GDN replay
  verify and commit even single-token steps. A GDN step without replay updates base state in place.
- **Only the last pipeline-parallel rank raises the event.** The worker is part of the model's
  epilogue, which the other ranks skip, so their managers keep the state as the verification
  wrote it.
- **Device operations only.** The event is raised inside the model's forward, which can be under
  CUDA graph capture. A manager launches device operations on the tensors of the record and does
  not synchronize with the host.
- **Qwen4Exp stages only what an acceptance commits.** The manager decides it:
  `ple_speculative_record()` returns a record, and `commits_qsa_speculative_record()` is true,
  only under `MTPWorker` and `MTPEagleWorker`, and for QSA only in the target's layers. Anywhere
  else the PLE layer and the QSA indexer stage nothing, so the manager commits every record it
  holds. A layer's forward drops the record of its earlier one, and `shutdown()` clears what is
  left.
- **Handlers on the worker run first.** State that a model keeps on its own modules and registers
  with `register_auxiliary_state_handler()` is committed right before the worker raises
  `AUXILIARY_STATE`. No main-tree model registers a handler: the registry is kept for the
  `modeling_v2` Qwen4Exp targets, and `_is_mamba_hybrid_cache` on the workers for the
  `modeling_v2` workers described below. State of a main-tree model goes on the manager.

A host drafter (NGram, user-provided) has no worker and raises no event. The executor hands the
accepted tokens of such a step to the manager through `update_resources()`. For NGram, the V1
`MixedMambaHybridCacheManager` commits the accepted state there with `update_mamba_states()`, and
`KimiK3HybridCacheManager` and `Glm5NextCacheManager` record the accepted counts for their next
replay.

Workers under `modeling_v2` that replace the step of a main-tree worker still check for a hybrid
manager and call `update_mamba_states()` and the registered handlers themselves, so a manager's
`AUXILIARY_STATE` answer is not reached from them. A `modeling_v2` model whose kernels apply the
acceptance themselves does not raise the event either.

## Family cache–kernel variant contracts

Each recurrent family defines a `VerifyMode` enum. Both the cache manager and its per-layer
cache payload expose this mode. Family metadata and mixers dispatch directly on the selected
storage variant without probing attributes or inferring behavior from optional tensors.

| Family | Enum (defined / re-exported) | Manager & layer-cache property | Variants | Shared startup gate |
|---|---|---|---|---|
| Mamba2 | `Mamba2VerifyMode` (`modules/mamba/replay_metadata.py`, `modules/mamba/cache_manager.py`) | `mamba2_verify_mode` | `INTERMEDIATE`, `REPLAY` | `uses_mamba_ssm_stochastic_rounding(requested, ssm_cache_dtype)` |
| GDN | `GDNVerifyMode` (`modules/fla/gdn_metadata.py`, `modules/fla/cache_manager.py`) | `gdn_verify_mode` | `INTERMEDIATE`, `CACHED_REPLAY`, `FLASHINFER_RING_REPLAY`, `MTP_REPLAY` | `gdn_mtp_replay_layer_unsupported_reason(layer)` |
| KDA | `KDAVerifyMode` (`modules/kimi_kda/kimi_k3_mamba_metadata.py`, `modules/kimi_kda/cache_manager.py`) | `kda_verify_mode` | `INTERMEDIATE`, `FUSED_REPLAY`, `MTP_REPLAY`, `CHECKPOINT`, `REPLAY_2FP4` | `is_kda_verify_shape_supported(head_k_dim, head_dim, conv_kernel)` |

Rules:

- **One concrete state class per GDN variant.** `GDNReplayState` is an abstract base;
  `GDNCachedReplayState` (Triton double-buffered history and all-layer commit),
  `GDNFlashInferRingReplayState` (32-row ring buffer and `cache_base`), and `GDNMtpReplayState`
  each allocate and bind only their own variant's fields. `KDAReplayState` stays concrete because
  KDA fused verify and its `modeling_v2` subclasses instantiate and type-check it directly.
- **Shared family mixins.** `GDNReplayManagerMixin` (`modules/fla/cache_manager.py`) is mixed into
  `Qwen35HybridCacheManager` and `Qwen4ExpHybridCacheManager` (also owning `all_layer_state_pools()`
  with cache invalidation on bind restore and shutdown); `KDAReplayHost`
  (`modules/kimi_kda/cache_manager.py`) is mixed into `KimiK3HybridCacheManager` and
  `Glm5NextCacheManager`. All readers (V1/V2 mixers, metadata, and `modeling_v2` targets) dispatch
  on `mamba2_verify_mode`, `gdn_verify_mode`, or `kda_verify_mode` directly; only the orthogonal
  all-layer commit capability `use_gdn_cached_replay_all_layer_commit` remains a separate boolean.
  Metadata adapters also tolerate an absent family mode when a foreign or test manager does not
  expose one.
- **Non-speculative views and readiness.** Without speculative decoding, each V2 family manager
  returns a two-tensor `MambaLayerCache` view (`conv` and `temporal`) that exposes the family's
  `INTERMEDIATE` mode. On the manager, `mamba2_verify_mode` and `gdn_verify_mode` return `None`
  without speculative decoding, while `kda_verify_mode` returns `KDAVerifyMode.INTERMEDIATE`.
  KDA 2FP4 is the exception. Its manager and layer views report `REPLAY_2FP4` for ordinary decode,
  DSpark and context-only workers. Context-only workers have no replay history.
  On the Helix16 checkpoint manager, `kda_verify_mode` reports `KDAVerifyMode.CHECKPOINT` once
  checkpoint storage is selected, while a per-layer view reports `CHECKPOINT` only after its
  checkpoint buffers are bound.
- **V1 compatibility protocol.** V1 managers (`legacy.py`) implement `mamba2_verify_mode`,
  `gdn_verify_mode`, `kda_verify_mode`, `all_layer_state_pools()`, `inforward_snapshot_plan`,
  `replay_layer_group_id`, and `intermediate_state_indices`. `PythonMambaCacheManager.State` and
  `SpeculativeState` implement the per-layer mode properties and `uniform_verify_steps`. Call
  `uniform_verify_steps` only on a sliced per-layer view from `at_layer_idx()` with bound
  verification buffers. Plain `State` views and unbound views raise `RuntimeError`, and whole-pool
  `SpeculativeState` tensors keep the layer axis at dimension 0.

## Disaggregation

V2 disaggregated transfer reads recurrent-state metadata through manager declarations and the
runtime layout rather than checking for `MambaHybridCacheManagerV2`:

- **Layer-group classification and request slots.** `disaggregation/resource/kv_extractor.py`
  marks a layer group as `CacheKind.STATE` when its layers carry `SsmLayerConfig` in
  `impl.init_config.layers`. `KvCacheTransceiverV2` queries `get_request_state_slot(request_id,
  layer_group_id=...)` for each transferable `CacheKind.STATE` group and checks
  `cache_keeps_recurrent_state()` when rejecting pipelined transfer.
- **Role layouts, ignored roles and peer validation.** Role sharding, untransferred roles and
  receiver-rebuilt roles are stated in `page_table_spec()` alongside the `get_disagg_*` hooks; see
  `../PAGE_TABLE_SPEC_GUIDE.md`. After filtering ignored roles, peer validation and pool matching
  reject transferable `CacheKind.STATE` roles declared on only one side of a shared global layer,
  while preserving pipeline splits, one-sided draft layers and context-only caches.
- **Replay and side buffers.** Generation-only replay and side buffers — both `replay_state`
  regions (whose own slots can move independently while the recurrent-state slot stays fixed, so
  they are never addressed through recurrent slots) and buffers returned by `shared_buffers()`
  (which share the recurrent-state slot) — must be listed in `get_disagg_ignored_roles()`. The
  extractor drops them before peer validation, which is why a context worker without replay buffers
  pairs with a generation worker that has them (receiving workers either seed them in
  `on_state_transfer_complete()` or reset them on admission); see `../REGIONS_DEVELOPER_GUIDE.md`.

## Adding a recurrent family

1. Implement `get_recurrent_state_spec` on the model class, or declare the state in `routing.py`
   for a Modeling V2 family without a built-in model class. Declare one entry per target layer and
   only base state. Give each plane its whole shape and how ranks split it. For a family-specific
   SSM cache dtype rule, implement `get_recurrent_state_dtype` or register the policy with
   `@recurrent_state_dtypes` in `routing.py`.
2. Subclass `MambaHybridCacheManagerV2` in the family module and declare the subclass beside the
   recurrent state: through `get_recurrent_kv_cache_manager_cls` on the model class, or the
   Modeling V2 manager selector. Derive any family-specific attention geometry or constructor
   options from `model_config`, `model` and `sparse_attention_config` in `__init__` before calling
   `super().__init__`. A family whose recurrent layers keep no SSM state declares its buffers in
   `_get_recurrent_buffer_configs`, names one of them `_state_anchor_role`, and overrides
   `_setup_states()` to bind its buffers through `_get_state_buffer()`: the inherited
   `_setup_states()` binds the SSM and convolution state.
3. In every VLM wrapper around a built-in model, forward `get_recurrent_state_spec`,
   `get_recurrent_state_dtype` and `get_recurrent_kv_cache_manager_cls` to the same text
   backbone. Accept both the composite config and the text config used to build that model.
   Forward `requires_kv_cache_manager_v2` when the model overrides it. The loader reads it on
   the wrapper class.
   Forward `allows_separate_draft_kv_cache` when the text model declares an MTP cache policy.
4. Return `True` from `requires_kv_cache_manager_v2` unless the V1 hybrid managers hold the
   family's state. They hold it only for a family with a branch in
   `legacy_recurrent_manager_arguments` (`mamba_cache_manager/legacy.py`); for any other family,
   a setting that leads to a V1 manager fails at construction. For a model that returns `True`,
   `get_kv_cache_manager_cls` rejects `use_kv_cache_manager_v2=False`, non-Python or non-NIXL
   disaggregated transceivers, and `TRTLLM_USE_PY_MAMBA` or `TLLM_MAMBA_MANAGER_PREFERENCE`. It then
   enforces `_validate_v2_mamba_block_reuse_without_rebalance` and returns the resolved V2 manager
   class.
5. Declare memory beyond the base state as regions (`../REGIONS_DEVELOPER_GUIDE.md`).
6. When a verification forward writes state beside the base state that a rejection has to undo,
   hold what it staged on the family's manager and commit it in an override of
   `_commit_auxiliary_speculative_state()` (see Speculative acceptance for the workers that raise
   the phase).
7. Add the family's configuration to `test_recurrent_state_spec.py`. The test compares the
   declaration with the buffers the manager allocates, and with the family's geometry function
   when the declaration is converted from one.
8. `tools/layer_wise_benchmarks` supports a family only through a branch of its own.

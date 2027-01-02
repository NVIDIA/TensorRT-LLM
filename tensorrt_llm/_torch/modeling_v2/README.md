<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modeling V2

Modeling V2 is now the recommended way to write models in TensorRT-LLM, where each
model family and each deployment-specific ModelCore owns its own code. With coding agents,
writing specialized model code and kernels is cheap. Reviewing and maintaining
changes to code that every model shares is the expensive part. Modeling V2
keeps model-specific code inside its family or ModelCore, so a change to one model
cannot break another, and it reuses TensorRT-LLM's serving runtime and shared
operators for everything else. The trade-off is some duplicated code between
models. For example, the DeepSeek R1 ModelCore loads its own weights and calls its
MLA projections, normalization, RoPE and attention operations directly in its
forward pass, so it can be optimized without affecting any other model.

The [code rules](CODE_RULES.md) say what Modeling V2 code has to satisfy when it
merges. They apply when a pull request is cleaned up for merging, not while the
code is being written and its performance explored.

## Using it

The `modeling_v2` LLM API option selects the implementation:

| `modeling_v2` | Behavior |
|---|---|
| `off` | Use Modeling V1. No Modeling V2 routing or ModelCore code is loaded. |
| `auto` (default) | Use a Modeling V2 ModelCore if one matches this deployment; otherwise use Modeling V1. |
| `require` | Use a Modeling V2 ModelCore, or raise an error that says why none matches. |

Because `auto` is the default, a deployment that a ModelCore matches runs on
Modeling V2 without any option set. Every other deployment runs on Modeling V1
as before. ModelCores decorated with `@disable_v2_by_default` are the exception:
under the default they are skipped, and a deployment uses them only when it
sets `modeling_v2` to `auto` or `require` itself. See
[Adding a family or a ModelCore](#adding-a-family-or-a-modelcore).

Python API:

```python
LLM(model, modeling_v2="require")
```

`trtllm-serve` configuration:

```yaml
# trtllm-serve --config serve.yaml
modeling_v2: require
```

To opt out and always use Modeling V1, set `modeling_v2="off"` in the Python
API or `modeling_v2: "off"` in the configuration file. Quote it there: YAML
reads a bare `off` as `false`, which the configuration rejects.

Use `require` when you validate or benchmark a ModelCore, so the run cannot fall
back to Modeling V1 without you noticing. A ModelCore can also read the mode with
`resolved_mode()` when it is constructed. Under `auto`, its constructor can
raise `NoTarget` to decline, and the engine then uses Modeling V1 for the
whole model. Under `require`, the same `NoTarget` is an error.

## Families, ModelCores and Targets

A **family** is a directory `models/<family>/`. It usually covers one Hugging
Face architecture, the `architectures[0]` value in the checkpoint's
`config.json`. It owns the routing for that architecture and any code its
ModelCores share. You can scope a family more broadly or more narrowly if that
fits the models better.

Modeling V2 code is organized as family → ModelCore → Target.

A **ModelCore** is a directory `models/<family>/<model_core>/` that holds one
complete model implementation, and the model built from it. Routing selects a
ModelCore for a specific set of checkpoint, GPU and parallel configurations.
A ModelCore owns the model's weights in one format and the state derived from
them, such as dimensions and communication groups. A ModelCore does not import
code from its sibling ModelCores. It can use its family's shared code, the shared
operation catalog and the TensorRT-LLM runtime, but not Modeling V1 model code.
See [Modeling V1 code](#modeling-v1-code).

ModelCore directories are usually named `<checkpoint>__<sm>__<parallel>`, with
double underscores between the three parts:

* `<checkpoint>` identifies the checkpoint, for example `r1_0528_nvfp4`.
* `<sm>` is the GPU architecture, for example `sm_103`, or `sm_10x` for code
  that runs on SM10x.
* `<parallel>` is either one parallel layout, for example `tp4`, or `default`.
  A `default` ModelCore derives its sharding from the engine's `Mapping` and runs
  every layout its `route` admits.

The class that `route` returns contains the same three parts in CamelCase, for example
`ModelingV2DeepseekR10528Nvfp4Sm10xDefault` in
[`r1_0528_nvfp4__sm_10x__default`](models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/).
These names are conventions, not requirements. The one rule is for a
vision-language composite, whose class name ends with `ForConditionalGenerationV2`
(see [Multimodal targets](#multimodal-targets)).

In code, a ModelCore is two classes: the `DecoderModelForCausalLM` subclass
that `route` returns, and the `DecoderModel` it wraps as `self.model`, which
holds the weights and the Targets. The runtime expects this shape; both classes
belong to the ModelCore.

A **Target** is one execution path of a ModelCore: a class that calls
operations to run the forward pass for one kind of step, on the ModelCore's
weights. A ModelCore can contain several
Targets and picks one on each forward step from host-side values of the step,
such as prefill versus decode or the number of tokens. The DeepSeek R1
ModelCore, for example, has separate `PrefillTarget` and `DecodeTarget`
classes. A Target holds no weights of its own.

The two levels follow from one rule: a ModelCore owns the weights in one
format, and all of its Targets run on the same weights. A factor that changes
how weights are sharded, packed or quantized is decided at load time and
selects a ModelCore. A factor that only changes the computation on the same
weights is decided per step and selects a Target.

ModelCore and Target are concepts, not base classes. Nothing in the code
inherits from a `ModelCore` or `Target` class, so neither constrains how a
model stores its weights or runs its forward. Every ModelCore still has both
levels. In
[`glm_5_3_flash_fp8__sm_10x__tp4`](models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/modeling.py),
for example, `Glm53FlashFp8Sm10xTp4Core` holds the weights, builds a
`PrefillTarget` and a `DecodeTarget` in `post_load_weights`, and picks one of
them in each `forward`.

Some identifiers predate these terms: `NoTarget` and
`config.modeling_v2_target` refer to the ModelCore that routing selects.

## Code layout

```text
modeling_v2/
├── _router_index.py           # Route registration and ModelCore resolution
├── _features.py               # Feature support declarations and checks
├── _native.py                 # Loads family native libraries
├── multimodal.py              # Base class of vision-language targets
├── catalog/
│   ├── _op.py                 # OpWrapper: the operation contract
│   └── <category>/            # Operations called directly by multiple families
├── weight_layout/             # Shared weight layout contracts
├── eplb/                      # Expert-parallel load balancing for ModelCores
└── models/
    ├── __init__.py            # Imports every family's routing.py
    └── <family>/
        ├── routing.py         # route(): picks a ModelCore or raises NoTarget
        ├── ops/, kernels/     # Optional: code shared by the family's ModelCores
        ├── csrc/, fake_ops.py # Optional: family native code
        └── <model_core>/
            ├── modeling.py    # Model construction and forward
            ├── weights.py     # Checkpoint mapping, loading and sharding
            ├── ops/, kernels/ # Optional: ModelCore-only operations and kernels
            └── csrc/, fake_ops.py  # Optional: ModelCore native code
```

The layout inside a family is a convention that the existing families follow,
not a requirement. Organize a family's files in whatever way suits its
implementation. Native code is the exception: the build looks for it in fixed
locations, described in the
[native code guide](../../../cpp/tensorrt_llm/modeling_v2/README.md).

Put code at the narrowest scope that uses it:

| Scope | Put here | Location |
|---|---|---|
| ModelCore | Code only this ModelCore uses | `models/<family>/<model_core>/` |
| Family | Code shared by ModelCores of one family | `models/<family>/` |
| Catalog | Operations called directly by multiple families | `catalog/<category>/` |
| EPLB | Shared layer registration, slot management and routing for expert-parallel load balancing | `eplb/` |

If two ModelCores in one family need the same code, move it to the family instead of importing
it from a sibling ModelCore. Duplicating code between ModelCores is fine. At merge,
identical kernel and op files follow the [code rules](CODE_RULES.md#kernel).
Whether to merge other code is the family owners' decision.

## Modeling V1 code

A ModelCore builds its model from operations: catalog operations and its
family's and its own operations and kernels. From the rest of TensorRT-LLM,
it uses only runtime interfaces, for example:

* `DecoderModel`, `DecoderModelForCausalLM`, `ModelConfig` and `Mapping`.
* Attention and speculative metadata, and the KV cache managers.
* Types, sampling and logits processing.
* Shared MoE code in [`_torch/moe/core/`](../moe/core/), including the EPLB engine.
* The multimodal base and utilities in `_torch/models/`: `MultimodalModelMixin`,
  `MultimodalEncoderMixin` and `modeling_multimodal_utils`. A vision-language
  target inherits the first through `MultimodalModelForCausalLM`
  ([`multimodal.py`](multimodal.py)), and its tower the second. It does not
  subclass or call a Modeling V1 model, vision tower, layer, attention backend
  or MoE.
* Kernels, wherever they are in TensorRT-LLM. A kernel that `forward` runs is
  called through an operation.

A ModelCore does not import, subclass or call Modeling V1 model code: the model
classes in `_torch/models/`, the layers in `_torch/modules/`, MLA and the
attention backends in `_torch/attention/`, and the fused MoE modules in
`_torch/moe/fused_moe/`: `ConfigurableMoE`, `create_moe`, `MoEScheduler` and the
`MoEImplBase` subclasses.
This applies to every part of the ModelCore: each of its Targets, the shapes a
fast path does not cover, and weight loading. The
[DeepSeek R1 ModelCore](models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/) is an
example that uses no Modeling V1 model code.

## Adding a family or a ModelCore

1. **New family only:** create `models/<family>/routing.py` with a `route`
   function decorated with `@routes("<Architecture>")`, and import that module
   in [`models/__init__.py`](models/__init__.py). See [Routing](#routing).
2. Create `models/<family>/<model_core>/` with `modeling.py` and `weights.py`,
   following the naming in [Families, ModelCores and Targets](#families-modelcores-and-targets). See
   [Model lifecycle](#model-lifecycle).
3. In `route`, return the ModelCore class for the configurations it supports.
   Under the default `auto` mode, every deployment `route` returns the ModelCore
   for switches to it as soon as the ModelCore lands. To keep a ModelCore opt-in
   until it is validated, decorate its class with `@disable_v2_by_default`
   (from `tensorrt_llm._torch.modeling_v2`). Deployments then use
   it only when they set `modeling_v2` to `auto` or `require` explicitly.
   A ModelCore with MoE layers also declares the MoE tactics it honors, a
   ModelCore that implements expert load balancing declares its modes with
   `@MoeLoadBalancer.supported`, and a ModelCore whose core dispatches steps to
   separate prefill and decode step targets lists `(PrefillTarget, DecodeTarget)`
   in `step_targets` and declares engine features such as `@PrefillCudaGraph.supported`
   on each step target. See [Routing](#routing) and [Engine features](FEATURES.md).
4. Use catalog operations where they fit. Add new operations as `OpWrapper`s
   with tests. See [Writing operations](#writing-operations).
5. For C++/CUDA code, follow the [native code guide](../../../cpp/tensorrt_llm/modeling_v2/README.md).
6. Add unit tests and a whole-model accuracy test, and add them to the CI test
   lists. See [Testing and validation](#testing-and-validation).
7. Add the new paths to [CODEOWNERS](../../../.github/CODEOWNERS). Families
   with their own owners list three paths: the package directory, the unit
   test directory and the accuracy test directory.
8. Update the support matrix in
   [Supported Models](../../../docs/source/models/supported-models.md) (and
   [the architecture allowlist](../../usage/architecture_allowlist.py) for new
   public architecture identifiers) when adding a routed family or architecture,
   promoting a model from a side branch onto `main`, or adding newly validated
   hardware, modalities or matrix features; see
   [Support matrix](CODE_RULES.md#support-matrix).

## Model lifecycle

A language ModelCore implements the existing `DecoderModel` and
`DecoderModelForCausalLM` interfaces directly. A vision-language ModelCore
subclasses `MultimodalModelForCausalLM` and holds a language ModelCore as
`llm` (see [Multimodal targets](#multimodal-targets)). The model lifecycle has
these steps:

* **Constructor:** builds the model structure and parameters.
* **`load_weights`:** loads checkpoint weights into the model. Put weight
  mapping, transformation and sharding in `weights.py`.
* **`load_checkpoint`** (optional): reads the checkpoint directory itself. When
  a target defines it, the engine calls it in place of `load_weights` and opens
  no checkpoint file of its own. Use it for a checkpoint the target streams
  from its files, in its on-disk tensor names.
* **`post_load_weights`:** prepares the loaded weights, for example by
  transforming them or precomputing derived state. The default implementation
  in `DecoderModelForCausalLM` runs alias setup, weight transforms and derived
  state caching; override or extend it if the ModelCore needs more.
* **`forward`:** runs the model on the inputs and attention metadata from the
  engine.

Keep the sequence of operator calls in `forward` easy to read, with the
arguments passed explicitly. Helpers, modules and separate prefill and decode
Targets are fine when they make the code clearer or faster. The
[GPT-OSS ModelCore](models/gpt_oss/gpt_oss_120b__sm_10x__default/modeling.py) and
its [weight loader](models/gpt_oss/gpt_oss_120b__sm_10x__default/weights.py)
are a small example.

## Multimodal targets

A vision-language target declares its decoder and its towers on
`MultimodalModelForCausalLM`. The base constructs the decoder as `llm` and
stores the local towers in `self.mm_encoders`, an `nn.ModuleDict` keyed by
their declared names. Each modality and checkpoint prefix must have one owner.

```python
class MyTargetForConditionalGenerationV2(MultimodalModelForCausalLM):
    llm_class = ModelingV2MyTarget
    mm_encoder_specs = {
        "vision": MultimodalEncoderSpec(
            cls=MyTower, weight_prefix="model.visual.", modalities=("image", "video")
        ),
    }
```

Each spec constructs a tower with its checkpoint subconfig (for example,
`vision_config`) and the decoder activation dtype. Construction fails when the
checkpoint config has no subconfig for a declared tower.
A named subconfig set to `None` disables that tower.
`weight_prefix` accepts one prefix or a tuple of disjoint prefixes for a tower
and its projector. With `disable_mm_encoder`, the base skips tower construction
and matching values in the weight mapping it receives. The checkpoint reader
can still load an entire shard before calling the model.

Start with the mixin's `encode_multimodal_inputs`, `prepare_multimodal_inputs`
and `forward`. Override one only when the target has a clear reason. Together
they batch compatible tower inputs, reuse encoder outputs across chunks and
requests, and place each active embedding at its prompt position before calling
the decoder. For a decoder that needs extra arguments, use
`get_language_model_extra_forward_kwargs`. Both Qwen composites use it to pass the
original token IDs, including media placeholder IDs, to per-layer embeddings (PLE)
and one-model multi-token prediction (MTP).

Every routed V2 composite must pass the [CPU conformance test](../../../tests/unittest/_torch/multimodal/conformance/test_runtime_features.py).
It checks text and multimodal embedding fusion for each declared modality,
encoding once across prefill chunks, reuse across requests for cache-capable
targets, and zero tower calls for text-only and generation-only requests.

Prioritize P0 for new targets, including parity with the decoder's supported
graph modes. P1 features depend on the tower or deployment. The tier describes
onboarding priority. Check each target's actual support before enabling a feature.

| Tier | Feature | What the target supplies | Performance impact |
| --- | --- | --- | --- |
| P0 | Grouped encoding | Tower `build_batched_input(params)` packs in spec modality order, then request order. Tower `forward(**packed)` preserves that order. Processor `get_mm_item_metadata` supplies prompt-ordered `item_refs` and exact `output_embedding_lengths` for real and dummy inputs. A tower whose calls can exceed the encoder token budget declares its largest call in `max_call_tokens`; unless `encoder_max_num_tokens` is set, the KV profiler profiles that call. | Compatible requests share a tower call. |
| P0 | Chunked prefill | The processor identifies placeholders through `get_mm_token_ids` or the out-of-vocabulary range. It declares framing tokens through `get_mm_special_token_ids`. `find_mm_item_positions` locates item spans in the expanded prompt with metadata from `get_mm_item_metadata`. The default fusion uses the decoder's `model.embed_tokens`. | A chunk boundary inside an item reuses its encoded embeddings and selects only the active positions. |
| P0 | Text-only and generation-only execution | Inherit `select_multimodal_params` and the shared forward. Honor `disable_mm_encoder` at construction and weight loading. | Text and decode steps skip tower work. Text-only workers also save tower memory. |
| P0 | Encoder cache reuse across requests | All towers declare `supports_encoder_cache`. The processor must support stable media and preprocessing-argument hashes and supply exact per-item output lengths. For partial hits, declare `input_partitions` in `get_mm_item_metadata` or implement `build_multimodal_encoder_input` on the model. A local encoder and positive `encoder_cache_max_bytes` enable reuse. | A repeated item bypasses the tower. Partial hits encode only missing items. |
| P0 | Item scheduling | All towers declare `supports_mm_encoder_item_scheduling` for independently encodable items. Processor hooks are `get_mm_item_metadata` (costs and partitions), `get_mm_max_tokens_per_item`, `get_max_mm_encoder_output_embeddings` and `get_dummy_mm_data`. A tower with tighter limits can override the sizing and dummy hooks together. Supply `embedding_dim` and `embedding_dtype` if cached outputs differ from text embeddings. | The scheduler batches items within the encoder budget so one large request need not monopolize a step. |
| P0 | Media KV-cache reuse | Preserve media identity, prompt positions and token counts in the processor. | Matching prefixes reuse decoder KV blocks across turns. |
| P0 | Breakable prefill CUDA graphs | Declare `supports_multimodal_breakable_cuda_graph` when the decoder accepts staged `inputs_embeds`. Extend `prepare_breakable_cuda_graph_inputs` for additional per-step inputs. | Preparing text or fused embeddings before replay lets both paths share one captured decoder body and save launch overhead. |
| P0 | Decoder compilation and piecewise CUDA graphs | Inherit `apply_llm_torch_compile` to compile the decoder core. Check the decoder's supported piecewise graph modes. | Compiling only the decoder keeps variable-size tower work out of the compiled graph. |
| P0 | uint8 media | The processor accepts the loader's uint8 pixel format and supplies model-specific media I/O defaults through `get_preferred_media_io_kwargs` if needed. | Keeping pixels in uint8 reduces host storage. |
| P0 | Prefill-to-decode handoff | Processors with M-RoPE implement `export_decode_state` and `restore_decode_state` to preserve positions at decode. | A decode worker can continue from transferred prefill state without processing the media again. |
| P0 | Encoder data parallelism | Build the tower with the encoder mapping and batch independently encodable items. | Replicas distribute media encoding across GPUs. |
| P0 | Encoder attention | Each tower declares `supported_encoder_attention_backends`. Modeling V2 towers normally use a fixed catalog op (such as `catalog.attention.thop_attention` in encoder-only mode) and declare `frozenset()` rather than importing Modeling V1 attention backends. Only towers with multiple Modeling V2-compliant attention ops read `model_config.get_encoder_attention_backend(name, default)`. | Routing rejects unsupported `encoder_attention_backend` overrides fail-fast; towers stay decoupled from Modeling V1 attention backends. |
| P1 | Side-stream prefetch | Declare `multimodal_data_device_paths` and run safely on the current stream. Set `encoder_side_stream_max_ahead` with item scheduling disabled. | Prefetch can overlap upcoming encoder work with decoder execution. |
| P1 | GPU vision normalization | Image and video towers and the model class registered for the architecture declare `supports_vision_gpu_normalize`. The processor supplies raw pixels with `VisionNormalization`, and the packer calls `normalize_vision_pixels` after transfer. | Transferring uint8 pixels reduces host-to-device traffic and moves normalization off the CPU. |
| P1 | Encoder tensor parallelism | Shard tower weights and computation using the encoder mapping. | Sharding can reduce per-rank memory at the cost of communication. |
| P1 | Encoder CUDA graphs | The tower declares `encoder_cuda_graph_modality` and implements `_build_blocks_graph_runner`. | Replaying captured tower blocks reduces launch overhead for compatible shapes. |
| P1 | Encoder-to-prefill handoff | The processor reconstructs embeddings and their prompt layout in `build_disagg_prefill_multimodal_inputs` for a target that accepts the handoff. | A dedicated encoder worker can supply prefill embeddings and scale separately. |

Modeling V2 checks admission before batching. The base accepts in-vocabulary
prompt IDs. A target using out-of-vocabulary media sentinels needs admission
that validates them against its processor's exact IDs and placement.
For a context request, a V2 worker without a local encoder rejects raw media.
A V2 worker, with or without a local encoder, accepts attached embeddings only
if its model declares `support_mm_disagg`.
The Qwen composites encode their own media and reject attached embeddings during
prefill. M-RoPE positions alone require no encoder. Generation-only requests
skip encoder checks. Once the model is built, admission, item scheduling, the
encoder memory profile and the breakable prefill body read `disable_mm_encoder`
from the model's `ModelConfig`. The LLM arguments set it on every worker but
the encoder worker when `TLLM_MULTIMODAL_DISAGGREGATED=1`. A text-only target
sets it on its own `model_config` as the last step of its construction, so a
target that refuses there leaves the user's setting to the built-in fallback.

| Media architecture | Composite | Existing encoder | Text-only targets | Disabled P0 features |
| --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next (sm103, sm107) | FP8 and NVFP4 | — | — | Item scheduling (vision tower runs inline without item-level scheduling), encoder data parallelism (replicated vision tower; not wired for encoder DP) |
| GLM-5.3-Flash | — | — | FP8 and NVFP4 TP4 on sm100/sm103, NVFP4 default and default MTP-fused on sm100 | — |
| Kimi K3 | — | — | Both sm100 MXFP4 TP16 targets and the sm107 NVFP4 TP1, DEP16 and both Helix8 targets | — |
| Kimi K3.1 Pro | — | MXFP4 TEP/DEP on sm103, MXFP4 and NVFP4 default on sm10x, NVFP4 DEP16/TEP8 on sm107 | MXFP4 helix8 on sm103, NVFP4 helix8 on sm107 | — |
| MiniMax-M3 | — | — | NVFP4 TP4/TP8 on sm103 and TP2/TP4/TP8 on sm107 | — |
| MiniMax-M3.1-Flash (sm107) | — | DEP | TP2, TP4, TP8, TP2 context and DEP2 context | — |
| Mistral 5 Flash (sm100, sm103, sm107) | MXFP4 default (`Mistral5FlashMxfp4ForConditionalGenerationV2` on sm100/sm107), SM103 TEP (`Mistral5FlashMxfp4Sm103TepForConditionalGenerationV2`), SM103 DEP (`Mistral5FlashMxfp4Sm103DepForConditionalGenerationV2`) | — | MXFP4 (`Mistral5FlashMxfp4ForCausalLM`, `Mistral5FlashMxfp4Sm103TepForCausalLM`, `Mistral5FlashMxfp4Sm103DepForCausalLM`, or composite with `disable_mm_encoder: true`) | Item scheduling (`supports_mm_encoder_item_scheduling=False`, vision tower encodes inline), encoder data parallelism (`supports_mm_encoder_data_parallel=False`, replicated vision tower), breakable prefill CUDA graphs (`supports_multimodal_breakable_cuda_graph=False`; decoders set `supports_prefill_cuda_graph=False`), uint8 media (`supports_vision_gpu_normalize=False`, mistral-common normalizes images on CPU); M-RoPE P→D handoff is not applicable (Pixtral 2D RoPE is vision-only) |
| Mistral Large 4 | — | NVFP4 TP, TEP and DEP on sm103 and sm107 | NVFP4 default on sm103 (TP4, TEP4 and DEP4, speculation off) | — |
| Qwen3.8-27B (sm120) | — | — | NVFP4 TP1 | — |

The Qwen processor supplies M-RoPE positions, item partitions and merged output lengths.
Both Qwen towers support encoder caching and GPU vision normalization and encode
inline or with side-stream prefetch. Neither supports item scheduling.

The FP8 checkpoint also supports encoder CUDA graphs for images and video.
Graphs are off by default. Disable side-stream prefetch before you enable graphs.
For example, set `multimodal_config.encoder_cuda_graph.vision` to
`{buckets: [[784, 1]], enable_padding: false}` for one 448 x 448 image.
A pair specifies the total patch count and the number of frame groups.
The tower runs eagerly when no bucket fits. The physical limit is 32768 patches.
Padding reserves one of these patches. Automatic capture respects this limit.
Use at most 32767 real patches per explicit padded bucket.

A composite with `disable_mm_encoder`,
such as a prefill worker with `TLLM_MULTIMODAL_DISAGGREGATED=1`, builds no
tower and serves text only. Admission refuses media and attached
embeddings one request at a time.

The Mistral 5 Flash composites pair `Mistral5FlashMxfp4ForCausalLM` (sm100/sm107
default), `Mistral5FlashMxfp4Sm103TepForCausalLM` (sm103 TEP), and
`Mistral5FlashMxfp4Sm103DepForCausalLM` (sm103 DEP) with
`Mistral5FlashVisionFrontend` (`supports_encoder_cache=True`,
`multimodal_data_device_paths=("image.pixel_values", "multimodal_embedding")`,
`supported_encoder_attention_backends=frozenset()`). The tower packs multi-image
patch sequences through its 30-layer transformer without a per-image Python loop.
`Mistral5FlashMultimodalModel` sets `support_mm_disagg=True`, and
`Mistral5FlashInputProcessor.build_disagg_prefill_multimodal_inputs` reconstructs
embedding handoff layouts for encoder-to-prefill disaggregated serving. The SM103
composites additionally expose `Sm103MidchunkCacheManager` and SM103
`RuntimeHooks` on the outer routed class. The decoders set
`supports_prefill_cuda_graph=False` for both text and multimodal steps. Disabled
P0 and P1 flags are `supports_mm_encoder_item_scheduling=False`,
`supports_mm_encoder_data_parallel=False`,
`supports_multimodal_breakable_cuda_graph=False`,
`supports_vision_gpu_normalize=False`, and no encoder CUDA graph capture.

Name a new composite `<Target>ForConditionalGenerationV2`. Its decoder
keeps the name `ModelingV2<Target>`.

## Routing

Each family's `routing.py` defines one `route` function, registered with
`@routes(...)` for the architecture names it handles. `route` receives the
`ModelConfig`, the LLM arguments and the GPU's compute capability. It returns
a ModelCore class, or raises `NoTarget` with a message that names the requirement
that failed. [DeepSeek R1 routing](models/deepseek_v3/routing.py) is an example.

Each family decides what to route on, for example the checkpoint shape, GPU
architecture, parallel layout, speculative decoding mode or KV cache dtype.
Routing runs once, when the model is loaded, so per-step differences such as
batch composition or prefill versus decode are handled inside the ModelCore,
which picks a Target on each step.

Check in `route` every requirement the ModelCore has, not only in the ModelCore's
constructor. A configuration that `route` declines falls back to Modeling V1
under `auto`; one that the constructor rejects with an assertion fails.

Expert load balancing (EPLB) is checked for every ModelCore. When a deployment
runs EPLB (`moe_config.load_balancer` is set, the architecture is in
`moe_model_arch_list` and the experts are split over more than one EP rank),
the loader creates the load balancer whichever class it builds, but only a
ModelCore that registers its MoE layers with it balances anything. After `route`
returns a ModelCore, the resolver checks the deployment's EPLB mode (`static`,
`online` or `per_layer_dynamic`) via the `MoeLoadBalancer` `AdvancedFeature`
(see [Engine features](FEATURES.md)): an innermost step target that does not
declare the mode with `@MoeLoadBalancer.supported(when=...)` is declined with
`NoTarget` (falling back to a built-in implementation under `auto` if one
exists, or raising under `require` and for V2-only architectures).

A family whose checkpoint has no Modeling V1 model also declares its input
processor in `routing.py` with `@input_processor_for(...)`. The function
takes the checkpoint config and returns a processor class, or `None` for
the default tokenizer.
When its layers carry recurrent state, a function decorated with
`@recurrent_state_specs(...)` declares that state as
`get_recurrent_state_spec` does for a Modeling V1 model class.
A function decorated with `@recurrent_kv_cache_managers(...)` returns the
family's recurrent KV cache manager class.

Use `@recurrent_state_dtypes(...)` in `routing.py` to declare an SSM cache
dtype policy by checkpoint `model_type`. A model class that overrides
`get_recurrent_state_dtype` takes precedence. The registry also serves
Modeling V1 classes that inherit the base hook and checkpoints with no
architecture name. A family can register architecture aliases with the
`architectures` argument for configs that omit `model_type`. A nonempty
`model_type` always takes precedence.
Routing can query the automatic dtype before it selects a target. The loader
validates explicit requests and checks the resulting state planes.
[Nemotron Shortcut routing](models/nemotron_shortcut/routing.py) is an example.

If MTP layers must share the target cache, call `register_shared_mtp_kv_cache`
in `routing.py` with the checkpoint's `model_type` values. This covers configs
that omit `architectures`. [GLM5Next routing](models/glm5_next/routing.py)
registers both the composite and text model types.

`route` reads no MoE tactic (`moe_config.tactic`, `speculative_config.moe_tactic`),
so a ModelCore with MoE layers declares the MoE implementation ids it runs.
`moe_impls_honored` lists the ids a `moe_config.tactic` may resolve to for the
ModelCore's experts, and `draft_moe_impls_honored` those a
`speculative_config.moe_tactic` may resolve to for its draft's experts. List
`ANY_MOE_IMPL` from `_router_index.py` when `create_moe` builds the experts and
only that module runs them, and only the id whose buffers they read when the
ModelCore's own kernels run the experts. A ModelCore that declares neither honors no
tactic: under one, `modeling_v2="auto"` falls back when a built-in model exists and
`"require"` fails. The [Kimi K3 ModelCores](models/kimi_k3_vl/) declare both.

Innermost step targets also declare the engine features they serve, such as
`PrefillCudaGraph` (`@PrefillCudaGraph.supported(when=...)`), `MoeLoadBalancer`,
and any unsupported basic feature (`@KvCacheBlockReuse.unsupported(when=...)`).
A ModelCore whose core dispatches steps to separate prefill and decode classes
lists them in `step_targets = (PrefillTarget, DecodeTarget)` and places all
feature decorators on those innermost step targets (never on the outer ModelCore
class itself, which raises `TypeError`), so each step target declares only the
conditions that hold for its own steps; a class without `step_targets` is its own
single step target. See [Engine features](FEATURES.md) for the two feature kinds
(`BasicFeature` and `AdvancedFeature`), `warning_if_not_support`, how each is
checked once `route` returns, and what every target declares today.

How the model loader resolves a ModelCore:

```text
LLM(model=..., modeling_v2=...)  ->  ModelLoader
                                        |  model defaults applied to llm_args
                                        |
                                        +-- modeling_v2_resolve_on_all_ranks(config, llm_args)
                                              |
                    _router_index.py          +-- architectures[0] -> routing module
                    models/<x>/routing.py     +-- route(model_config, llm_args,
                                              |         compute_capability)
                                              |         -> ModelCore class, or NoTarget
                                        |
                                     config.modeling_v2_target = class
                                        |
                    AutoModelForCausalLM._resolve_class(config)
                                        |
                                     returns that class; the registry is not consulted
```

## Speculative decoding

A ModelCore supports speculative decoding in one of two modes:

* **Split: the ModelCore plus a speculative worker.** The ModelCore
  implements the main model, and one of the engine's speculative workers
  verifies, accepts and drafts after the ModelCore's forward. This supports the
  engine's existing speculative methods quickly. The ModelCore inherits
  `SpecDecOneEngineForCausalLM`, or builds the worker with `get_spec_worker`. It
  can also subclass the worker to speed up some of its steps, as
  `GlmMtpWorker` in the
  [GLM-5.2 sm_103 tp8 ModelCore](models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tp8/spec_worker.py)
  does. For one-model MTP, the drafter normally builds the built-in MTP layer
  for the checkpoint's model type; a ModelCore that has its own MTP layer names it
  in its decoder model's `mtp_layer_cls`, and the drafter builds that class
  instead. Example: `glm_5_3_flash_nvfp4__sm_100__default` in the
  [GLM-5.3-Flash family](models/glm5_next/), with the engine's MTP worker.
* **Fused: speculation in the ModelCore's forward.** The ModelCore runs the whole
  speculative step (verification, acceptance and drafting) as part of its own
  `forward`, and builds no worker. Example:
  `glm_5_3_flash_nvfp4__sm_100__default_mtp_fused`, which runs one-model
  MTP-Eagle.

### Routing

When a family has a fused ModelCore for a deployment, `route` chooses it over the
split ModelCore: a fused ModelCore can optimize the step for that one deployment, so
it is usually faster. A fused ModelCore usually supports a narrower set of
speculative configurations than the split ModelCore, so `route` checks the fused
ModelCore first and returns the split ModelCore for the deployments the fused ModelCore
declines.

More generally, when several ModelCores of a family support a deployment, `route`
checks the most specialized one first, the one written for the narrowest set of
deployments, and falls through to the more general ones. This holds with or
without speculative decoding: a ModelCore written for one parallel layout can come
ahead of the split ModelCore for that layout's deployments without speculation
too. A fused ModelCore ahead of its split sibling is one case of this rule.

### Writing a fused ModelCore

#### Required

A fused ModelCore takes the same inputs and returns the same outputs as the split
path, so the runtime schedules both modes the same way: it packs the inputs,
runs the speculative sampler and rewinds the KV cache without knowing which
mode the ModelCore uses.

* **Inputs.** Keep the causal LM `forward` signature, with `attn_metadata`,
  `input_ids`, `position_ids` and `spec_metadata`, packed by the engine as for
  the split path; add no inputs of your own. Read the step from
  `spec_metadata`: the previous step's drafts (`draft_tokens`), this step's
  draft length (`runtime_draft_len`), the rows that need logits
  (`gather_ids`) and each request's sampling parameters. A batch can mix
  context and generation requests, with context requests first.
* **Outputs.** Return the dict the speculative sampler reads. With `B`
  requests and `K = runtime_draft_len`:

  | Key | Shape | Contents |
  |---|---|---|
  | `logits` | verify rows x vocabulary, or empty | The verify logits; empty when the step samples without materializing them |
  | `new_tokens` | `[B, K+1]` | The tokens accepted this step; a context request defines column 0 only |
  | `new_tokens_lens` | `[B]` | Tokens accepted per request: 1 + accepted drafts |
  | `next_draft_tokens` | `[B, K]` | The drafts to verify next step |
  | `next_new_tokens` | `[B, K+1]` | Each request's last accepted token, then its drafts: the next step's input under the overlap scheduler |

  With `K = 0` the dict has the same keys, and `next_draft_tokens` is
  `[B, 0]`. A ModelCore that returns empty `logits` refuses, in
  `validate_request`, the requests that need them, such as requests with
  logits post-processors; the speculative sampler already refuses logprobs
  and context or generation logits.
* **Naming.** When a fused ModelCore is a variant of a split ModelCore, written
  for the same checkpoint, GPU and parallel layout as that split sibling, name
  it after the sibling with a suffix on the parallel segment that names the
  mode, for example `<checkpoint>__<sm>__<parallel>_mtp_fused`, and carry the
  suffix into the class name, for example
  `ModelingV2Glm53FlashNvfp4Sm100DefaultMtpFused`. A ModelCore written on its own,
  with no split sibling, follows the plain ModelCore naming in
  [Families, ModelCores and Targets](#families-modelcores-and-targets), even where its deployments
  overlap another ModelCore's, and states the modes it fuses in its module
  docstring.

#### Recommendations

* **Engine attributes.** The engine reads `spec_worker` with a `None`
  default; set `spec_worker = None` to state that no worker runs. It reads
  `draft_config` only when it loads a separate draft checkpoint into
  `draft_model`, so set it only for such a drafter.
* **Routing.** Decline what the fused ModelCore does not support in `route`,
  not only in its constructor, so the deployment falls to the split ModelCore
  instead of failing. Write each ModelCore's unsupported conditions as one
  function that returns the reasons, which `route` selects on and `NoTarget`
  reports, as the [GLM-5.3-Flash routing](models/glm5_next/routing.py) does.
* **Draft KV.** Write the draft KV into the layers the engine allocates for
  the drafter (`get_num_spec_layers`; one layer at index `num_hidden_layers`
  for one-model MTP-Eagle), within the `max_draft_len - 1` extra tokens it
  reserves per sequence, and leave the rewind of rejected tokens to the
  engine. Update `kv_lens` per draft step: step 0 drops the rejected drafts,
  and each later step adds one.
* **Attention metadata.** Restore the attention metadata fields the stock
  MTP-Eagle worker restores after its draft loop: the sequence lengths, the
  speculative packed mask, position offsets and generation lengths, and
  `all_rank_num_tokens`. CUDA graph warmup replays the forward on the same
  metadata. Save the lengths with `prepare_for_spec_dec` and restore them with
  `restore_from_spec_dec` in a `finally` block, so a failed step, such as an
  out-of-memory error during warmup, does not leave them changed. Like the
  worker, the draft chain leaves `num_contexts`, `host_request_types` and
  `kv_lens_cuda` changed.
* **Per-token state.** Commit recurrent, conv or indexer state written per
  token for the accepted tokens only, for example through the cache manager's
  `update_mamba_states`.
* **Unsupported requests.** Refuse in `validate_request` the requests that
  need an output the ModelCore does not return, such as full-vocabulary logits
  for logprobs. Return `False` from `set_guided_decoder` when the step runs no
  guided decoder.
* **Weights.** Share the ModelCore's LM head and embedding with a drafter that
  uses them rather than copying them. Append a draft layer that lives in the
  ModelCore's checkpoint to `model.layers`, so its weights load with the decoder
  layers.
* **CUDA graphs.** Make every shape depend only on the step's host integers
  (batch size, number of context requests, draft length), so the whole step is
  captured in one CUDA graph with the ModelCore.

## Expert load balancing (EPLB)

EPLB places a MoE layer's experts in slots split evenly over the EP ranks,
with spare slots holding more copies of the hot experts, so a rank's load
follows its share of the slots rather than of the experts. Deployments
configure it with `moe_config.load_balancer`; see the
[EPLB example](../../../examples/wide_ep/ep_load_balancer/README.md).

The engine owns the load balancer. A ModelCore that implements EPLB plugs its
MoE layers into it:

| Owner | What it does |
|---|---|
| Model loader | Creates the balancer around the model when the deployment runs EPLB (`moe_load_balancer_mode`), and registers weight slots and finalizes it after the weights load. |
| Executor | Wraps every forward in a balancer iteration, turns statistics and updates off during warmup, and shuts the balancer down. |
| Resolver | Builds a ModelCore for an EPLB deployment only if its innermost step target(s) declare the deployment's mode with `@MoeLoadBalancer.supported` (see [Routing](#routing)). |
| Target | Registers its MoE layers, loads its experts by slot, routes expert ids to slot ids, and declines in `route` the layouts it has not measured EPLB at. Under online EPLB it also hands the balancer host copies of its experts, binds its slot weights to it, and runs every forward in its layers' forward scope. |

Modeling V1 and V2 register layers with the same [active load balancer](../moe/core/eplb/context.py).
For static and online EPLB, the ModelCore owns the layers it registers through
[`EplbLayers`](eplb/eplb.py). Only online EPLB uses a shared auxiliary stream and
a forward scope to hand the layers back to the balancer.
Targets that launch their own adaptive EPLB kernels derive their backend from
[`AdaptiveEplbBackendModule`](eplb/adaptive_eplb.py).
Dynamic and adaptive load balancers return their own layer handles.

For static and online EPLB, wrap each expert call in [`eplb_call`](eplb/eplb.py).
With a registered layer, `EplbLayer.call` passes its balancer handle to the
stateless [routing op](eplb/eplb_route.py) to map expert IDs to slot IDs.
Without EPLB, `eplb_call` returns the expert IDs unchanged.
For all-to-all dispatch, [`catalog/comm/moe_alltoall.py`](catalog/comm/moe_alltoall.py)
wraps the shared communication strategies in `_torch/moe/fused_moe/communication/`.

### Static EPLB in a ModelCore

Static EPLB keeps the placement it starts with (`layer_updates_per_iter: 0`).
A ModelCore implements it in four steps. The
[DeepSeek R1 ModelCore](models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/) is
the example.

1. **Slots.** `eplb_slots(model_config, layer_idx, num_experts)` returns a
   routed MoE layer's slots on this rank: `num_slots`, this rank's
   `slot_offset` and `local_slots`, and `slot_experts`, the expert each local
   slot holds. The placement can differ by layer. Without EPLB every expert
   has one slot and a rank's slots are its contiguous expert window, so one
   code path serves both.
2. **Registration.** At construction, make one `EplbLayers` and call its
   `register(slots, top_k, repeat_count)` for every routed MoE layer, in the
   order the layers run. That includes a draft layer from the ModelCore's
   checkpoint, with `repeat_count` the number of times one forward runs it
   (`max_draft_len` for one-model MTP). The loader builds the model inside
   the balancer's context, so the registration reaches it.
3. **Weights.** Size every expert weight and per-expert scale by
   `local_slots`, and fill slot `j` from checkpoint expert `slot_experts[j]`.
   An expert in two slots is loaded twice, and a rank reads only the experts
   its slots hold.
4. **Routing.** After the router's top-k, run each expert call inside
   `eplb_call(eplb, topk_ids)`, which yields the slot ids and the call's
   plan, and call the expert kernels inside it with `num_slots` as the expert
   count and `[slot_offset, slot_offset + local_slots)` as this rank's
   window. Pass `None` for `eplb` without EPLB, and the slot ids are the
   expert ids. Every rank that routes the same tokens gets the same slots, so
   a ModelCore that gathers its tokens before routing stays consistent; a
   ModelCore whose ranks each route their own tokens can pass
   `offset_by_ep_rank=True`, which spreads the ranks' tokens over an
   expert's replicas. Static EPLB's plan is None; the routing is a context so
   that a mode that places replicas per call can keep its plan until the
   kernels are enqueued.

Then declare the mode on the innermost step target(s) (`PrefillTarget` and
`DecodeTarget` when `step_targets` is set, or the ModelCore class itself when
`step_targets` is unset),
`@MoeLoadBalancer.supported(when=lambda feature: feature.mode == "static")`, and
gate the layouts in `route` on `moe_eplb_mode(model_config)`.

### Online EPLB in a ModelCore

Online EPLB (`layer_updates_per_iter > 0`) moves experts between slots while
the engine serves. Each forward, every routed layer's statistic records which
experts the tokens chose. Between forwards the balancer recomputes the
placement of a few layers, copies the moved experts' weights from host memory
into their new slots and reroutes to them. On top of the four static steps a
ModelCore does three more, and its innermost step target(s) declare
`"online"` as well, e.g.
`@MoeLoadBalancer.supported(when=lambda feature: feature.mode in ("static", "online"))`:

5. **Host copies.** While loading, call
   `EplbLayer.share_experts(slot_weights, expert_weight)` once per routed
   layer. `slot_weights` names every per-slot weight -- the operands, their
   block scales and any per-slot scalar the expert kernel takes -- and
   `expert_weight(name, expert)` reads one expert's weight in the slot layout,
   through the same cut and transform as a slot. It is called for the experts
   in `EplbLayer.host_experts`, this rank's share of its node, so the node
   holds every expert once. Those experts' checkpoint tensors are then read,
   which the ModelCore's coverage accounting has to expect.
   `share_experts` records the slot layout for these host copies.
   With `load_format=dummy`, the loader skips this step. DeepSeek R1 online EPLB
   cannot finalize the load balancer without these host copies.
6. **Binding.** After loading, call `EplbLayer.bind_slots(slot_weights)`
   before taking any view of those weights. When a recorded layout exists,
   `bind_slots` compares the names, shapes and dtypes against it.
   It separately checks that each weight owns its entire storage and that weights do not share storage.
   Only then does it move the weights to memory the balancer can write and register every slot.
   Earlier views keep reading the old storage. Binding the same weights again does
   nothing, as when the model loader runs a post-load hook twice. Every
   per-slot value the expert kernel reads has to be a bound slot weight: a
   value derived once from the slot's expert, such as an output scale
   computed while taking the views, keeps the old expert's value after a
   move. The balancer needs host-accessible device memory, which Grace
   systems have and x86 systems get from GDRCopy.
7. **The forward.** Run every forward inside `EplbLayers.forward_scope()`.
   The first call to a layer returns any earlier open layers to the load balancer.
   The outermost scope returns the remaining layers in registration order, even if the forward raises.
   The native worker waits for the first and last layers and those it updates.
   A missing hand-back can stall the next forward.
   If a global statistic fails, the scope still attempts to return the layers and join the stream.
   A failed global statistic or cleanup prevents the load balancer from queuing another iteration.
   A ModelCore can nest its forward scope inside one that also covers the draft steps.
   The outer scope then returns the draft layer even if the worker drafts nothing.
   Place the two ends of each layer's hand-over around its own work:
   * `EplbLayer.prepare()` before the layer's router starts waiting for the
     hand-over on the balancer's stream, which the layers share, so the
     router's work hides the wait.
   * `eplb_call(eplb, ids, rows=..., last=...)` finishes the wait on its first
     call of a forward and records the router's expert ids; its plan stays
     None, since the slots change only between forwards. `rows` names the
     rows that are tokens when the rest are padding, such as the rows an
     attention-DP gather pads, and `last` marks the last call of a pass over
     the layer: the forward's last call of a layer that runs once. Without
     `last`, `release` completes the statistic.
   * `EplbLayer.release()` after the layer's last expert kernel of the
     forward hands it back, and no call of the layer may follow in that
     forward. The forward's stream joins the balancer's when the scope ends,
     so the hand-back runs beside the rest of the forward.
8. **Under an alltoall.** A target whose ranks route their own tokens and
   exchange them with an alltoall (`comm/moe_alltoall`) registers its layers
   with `EplbLayers.register(..., view=TokenView.ALLTOALL)` and runs the
   dispatch, the expert kernels and the combine inside `eplb_call`. Each rank
   then counts only its own tokens' experts, so the histogram the balancer
   places by is the sum the forward's last dispatch gathers: pass
   `EplbLayer.local_statistic()` to that dispatch, and the dispatch's gathered
   statistic to `EplbLayer.gathered()`. Every rank routes every round, also with no tokens
   of its own, so every rank carries its histogram on the same dispatch. A
   layer registered with `repeat_count` (a draft layer) runs one pass per draft
   step: pass `last=True` on the last round of each pass, and the pass that
   completes `repeat_count` of them completes the histogram its dispatch
   carries. A forward that runs fewer passes, as when drafting stops early,
   carries none, and `release` completes an empty statistic on every rank. A
   forward that raised after a dispatch carried the histogram and before
   `gathered()` took what it returned is the exception to step 7: the layer
   refuses to go back, since the other ranks may have handed the balancer
   those histograms, and the next forward is refused too.
   Such a target passes `offset_by_ep_rank=True` to `eplb_call`, which
   spreads the ranks' tokens over an expert's replicas; a target that gathers
   its tokens keeps the default, since there every rank has to pick the same
   slot.

### Testing EPLB

A ModelCore that implements EPLB adds:

* **CPU:** its slots and weight manifest under a placement unlike the default
  one, with copies of an expert on several ranks and twice on one rank, and
  its routing decisions for each EPLB mode and layout. Under online EPLB,
  also the host copies its load hands over, against what a slot holding the
  same expert loads.
* **GPU:** the cells of the EPLB routing op and of the expert kernel at
  the shapes and slot windows the ModelCore calls them with (`TARGET_CELLS`),
  and its registrations against a real balancer in each mode it implements.
* **Accuracy:** its benchmark with EPLB at every layout it admits, with
  `modeling_v2="require"`. A slot loaded with the wrong expert still produces
  fluent text, so use a placement that differs from the default one in every
  layer. Under online EPLB, a run long enough for the balancer to move
  experts in every layer, the draft layer included.

## Writing operations

Wrap each kernel call that `forward` runs in a thin, stateless operation class
that makes its contract explicit. Put the operation in the narrowest
[scope](#code-layout) that uses it: the ModelCore's `ops/`, the family's `ops/`,
or `catalog/` when multiple families call it directly. Keep operations
used only by EPLB in `eplb/` with their callers. The
[`OpWrapper` base class](catalog/_op.py) defines:

| Member | Purpose |
|---|---|
| `__call__` | Calls the kernel. Every argument is passed explicitly. |
| `reference` | The expected result, computed in plain PyTorch. |
| `is_valid` | Rejects inputs that the kernel accepts but computes incorrectly. |
| `CELLS` | Input configurations the operation is tested on. |
| `ARCHS` | GPU architectures those configurations were tested on. |

Pass weights, state and configuration as call arguments, and keep persistent
state in the ModelCore. An operation's tests compare it with its `reference` on
its `CELLS`. If your ModelCore uses an operation with new shapes, layouts or
dtypes, add those cases to the operation's tests. The existing
[catalog entries](catalog/) and their tests under
`tests/unittest/_torch/modeling_v2/` are examples.

## Native code

C++/CUDA code for a family or ModelCore lives in its `csrc/` directory and builds
into one library per family. Do not put it under `cpp/tensorrt_llm/kernels/`
or `cpp/tensorrt_llm/thop/`. See the
[native code guide](../../../cpp/tensorrt_llm/modeling_v2/README.md) for
build declarations, namespaces, op and fake registration, loading and errors.

## Testing and validation

Put tests under `tests/`, in a directory that mirrors the code they test. CI
picks tests by that mirror, so a test outside it may not run. Inside a ModelCore's
test directory, the layout is up to the ModelCore.

For MoE-specific tests and shared helpers, follow the
[ModelingV2 MoE test rules](../moe/fused_moe/MOE_DEVELOPER_GUIDE.md#modelingv2-moe-test-rules).

| Tests | Location |
|---|---|
| Routing, loader and CI selection | `tests/unittest/_torch/modeling_v2/test_modeling_v2_*.py` |
| Catalog and EPLB operations | `tests/unittest/_torch/modeling_v2/<category>/`; MoE op contracts in `moe/ops/` |
| Family routing | `tests/unittest/_torch/modeling_v2/models/<family>/` |
| Family-shared code | `tests/unittest/_torch/modeling_v2/models/<family>/<path of the code>/` |
| ModelCore code | `tests/unittest/_torch/modeling_v2/models/<family>/<model_core>/` |
| Whole-model accuracy | `tests/integration/defs/accuracy/modeling_v2/<family>/<model_core>/` |
| Accuracy references | `tests/integration/defs/accuracy/references/` |

CI selects tests by the scope of the change:

* A change inside a ModelCore runs that ModelCore's unit and accuracy tests.
* A change to family-shared code runs its mirrored tests and the tests of
  every ModelCore that imports it. A family's `routing.py`, and its native code
  outside a ModelCore, run the whole family.
* A change to a catalog operation runs its category's tests and the tests of
  every ModelCore that imports it. Changes to `eplb/` or other shared
  infrastructure run all Modeling V2 tests.

Exact source-to-test associations retain additional named family and component
checks outside these prefixes. See the [CBTS selection rules](../../../jenkins/scripts/cbts/cbts/rules/README.md)
for these associations and shared-helper selection.

A ModelCore is a directory under `models/<family>/` whose class the family's
`route` returns. Give each ModelCore a mirrored unit test directory and an
accuracy test directory, `tests/integration/defs/accuracy/modeling_v2/<family>/<model_core>/`.
A ModelCore whose layout no CI stage or QA launcher can start has no accuracy test
directory; list it with the reason in `_WAIVED_ACCURACY_TARGETS` instead.
Make sure a test list under `tests/integration/test_lists/test-db/` reaches
every new test, either by file or by directory. CI does not run unlisted tests.
A ModelCore's accuracy tests may instead be listed under
`tests/integration/test_lists/qa/`, which runs on the QA schedule.
`tests/unittest/_torch/modeling_v2/test_modeling_v2_ci_selection.py` checks
the layout and the test lists.

Typical whole-model checks for a ModelCore:

* **Boot (local check):** build the engine, load the weights and generate a
  few deterministic tokens. This catches missing weights and basic execution
  errors before you run longer evaluations.
* **Accuracy:** run the checkpoint's evaluation and compare against its
  reference. Rerun it whenever a change affects numerics, weight loading or
  execution.
* **Acceptance:** with speculative decoding, also check the acceptance length.
  A wrong draft only slows decoding, so accuracy alone does not catch it.

Set `TRTLLM_MODELING_V2_VALIDATE=1` to make ModelCores that support it check, on
the first forward step, that the attention metadata fields they read still
exist. The check is off by default. Tests pass the variable to all ranks
through `env_overrides`.

Record workload settings and results in the test or in the evaluation report.

## FAQ

### Will duplicated code between models become unmanageable?

Some duplication is expected, and Modeling V2 accepts it on purpose. Judge its
cost over the whole life of the code: development, review, testing,
optimization and maintenance.

A ModelCore only has to handle the configurations it supports, so it has fewer
branches and abstractions than a model class shared by many checkpoints. That
makes it easier to read, test and optimize, even if similar code exists in
another ModelCore. Coding agents also make it cheaper to port a fix or feature
between similar implementations, though each ported change still needs testing
in every implementation it touches. When code is common enough, move it to the
family, or to the catalog if other families use it too.

A model-specific optimization can stay local without first being generalized.
A fix that clearly helps every user of shared code still goes into the shared
code.

### How does Modeling V2 make code review easier?

It lets reviewers spend their effort where a change has the most impact.
Agent-written model code is large: the
[Kimi K3 integration (PR #20893)](https://github.com/NVIDIA/TensorRT-LLM/pull/20893)
added more than 80,000 lines, including model-specific kernels, ModelCores and
tests. Reading every generated kernel line by line does not scale.

* **Runtime interfaces and shared code:** review closely, because changes affect
  other models. This includes model and runtime contracts, common runtime
  behavior, and catalog or family operations.
* **ModelCore structure:** review the ModelCore's scope, routing, weight loading and
  forward flow. Check that model-specific code stays inside the ModelCore and that
  its dependencies on shared code are explicit.
* **Isolated kernels in one ModelCore:** review the operation contracts, tests,
  accuracy and performance results. Read the kernel code in depth where
  assumptions are unclear or results look wrong.

This lighter review applies only to code that is actually isolated. A shared
change inside a large model PR still needs a full review. Keep shared changes
easy to spot, and send them as a separate PR when you can. Do not add
model-specific branches to shared code.

### Do I have to use a particular agent or workflow?

No. There is a reference agent workflow for developing Modeling V2 ModelCores, but
it is only one option. Use any agent, skill or manual workflow, for the first
implementation and for later fixes. What matters is the result: it uses the shared interfaces,
keeps model-specific code isolated, has clear owners, and has tests and
measurements that show it is correct and fast.

### Who owns and reviews a family or ModelCore?

The people who contribute a family or ModelCore maintain it, including its
kernels and tests. Record them in [CODEOWNERS](../../../.github/CODEOWNERS).

Model owners review the model code. Modeling V2 maintainers review the shared
design, interfaces and layout. Changes to shared runtime code or catalog
operations also need approval from the owners of that code, as usual.

### Does Modeling V2 replace Modeling V1 or change the user API?

Not now. Modeling V1 and V2 exist side by side, and adding a V2 ModelCore does
not require migrating any V1 model. Modeling V2 is the default workflow for
supporting new models: a new model is brought up as a Modeling V2 family. It is
also the place for optimizations specific to one model. Modeling V1 will eventually be
deprecated, as the models it supports are deprecated, but not now.

Users keep using the LLM API and `trtllm-serve`. The `modeling_v2` option
selects the implementation. It defaults to `auto`, which uses a Modeling V2
ModelCore where one matches the deployment and Modeling V1 everywhere else. See
[Using it](#using-it).

### Is Modeling V2 a separate inference engine?

No. Modeling V2 ModelCores run inside TensorRT-LLM and use its scheduler, KV cache
manager, distributed execution, sampling and serving, along with its
general-purpose operations. Families and ModelCores own only their model code and
specialized kernels.

That boundary may move as models need more customization. Model-specific
runtime policy can be split from shared services, but a change to common
runtime behavior still has to work for every other model. How to specialize
the runtime further is still being designed.

### Beam diagnostic validation

For Beam, `TRTLLM_MODELING_V2_VALIDATE=1` additionally enables repeated per-layer
metadata checks and per-step, all-rank routing agreement using device-to-host copies
and SHA-256 hashes. The serving adapter also enables checkpoint digests in this mode.
This is expensive diagnostic behavior, not only a first-forward contract check.
Use the same setting on every rank and leave it disabled for performance measurements.

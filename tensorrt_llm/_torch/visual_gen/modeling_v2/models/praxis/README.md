<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Developing Praxis-1 with Modeling V2

Runway Praxis-1 is a video-action robot policy. One call reads camera frames, robot state and an instruction, denoises future video jointly with a chunk of actions, and returns the chunk as robot commands. Praxis-1 is a V2-only family: it registers through the usual VisualGen entry point, so the public API, `trtllm-serve` and the checkpoint names need no switch. [VisualGen Modeling V2 developer guide](../../README.md)

## Run a target

Set `PRAXIS_CHECKPOINT` to a checkpoint directory or to one of the Hugging Face IDs in [checkpoint.py](checkpoint.py), and run from the repository root. The [example](../../../../../../examples/visual_gen/models/praxis.py) runs one call on a synthetic observation.

```bash
python examples/visual_gen/models/praxis.py --model "$PRAXIS_CHECKPOINT" \
    --visual_gen_args examples/visual_gen/configs/praxis-1-bf16-1gpu.yaml
```

The checkpoint holds only the DiT weights. The frozen Qwen3.5-2B text encoder and Wan2.2 VAE are separate repositories: the `pipeline_config` keys `text_encoder_path` and `vae_path` (the example's `--text_encoder_path` and `--vae_path`) take a local directory or a Hugging Face ID (`owner/repo/subfolder` downloads only that folder). `VisualGen.pipeline_config(model)` returns the defaults. Each worker logs its target in `AutoPipeline: Creating` and its MoE kernel in `Praxis-1: routed experts run on`.

## Layout

| Location | What belongs here |
| --- | --- |
| [praxis1/](praxis1/) | `Praxis1Pipeline`, the functional target: loading, the request schema and one policy call per request. |
| [pipeline_registry.py](pipeline_registry.py) | The router. |
| [checkpoint.py](checkpoint.py) | The checkpoint layouts, the registered Hugging Face IDs and a shard reader that loads one tensor at a time. |
| [config.py](config.py) | The DiT architecture read from the checkpoint config. It refuses variants whose numerics the family does not reproduce. |
| [components/](components/) | The DiT (a two-tower video backbone with MoE feed-forwards, and the action expert), the Qwen3.5 text encoder and the Wan2.2 VAE. |
| [ops/](ops/) | Units tested on their own: token layouts and masks of the window and the action expert, rotary tables, window attention, and the MoE with its kernels and torch reference. |
| [policy/](policy/) | The host-side policy: rigs, context stream, episodes, sampler and request mapping. It holds no model code and imports only numpy, torch and TRT-LLM's `maybe_pin_memory`. |

A deployment that needs a different implementation, such as routed experts packed for a quantized kernel, gets its own target next to `praxis1/` and a branch in the router. It reuses the components, ops and policy.

## Routing

The family registers when `register_pipelines()` in [modeling_v2/__init__.py](../../__init__.py) imports the `praxis1` target, which registers `Praxis1Pipeline` with the family [router](pipeline_registry.py) (`router=route`). VisualGen recognizes a Praxis-1 checkpoint by its root `config.json`: `"model_type": "praxis"` in the native layout, or `"type": "praxis"` with the model config under `model_config` in a LeRobot package. The pipeline registers `config_types=["praxis"]` for this. The [router](pipeline_registry.py) then returns `Praxis1Pipeline`, or raises `NotImplementedError` naming what is supported:

- **BF16 only.** A `quant_config` with a `quant_algo`, a per-layer quantization config or a VAE quantization config is refused; there is no quantized target yet.
- **One GPU.** The target implements no parallel layout, so any parallel size above 1 is refused: TP, Ulysses, ring, attention 2D, CFG, parallel VAE or text-encoder TP.
- **No CPU offload.** After loading, each MoE layer packs its routed expert banks into the layout of its kernel and releases the checkpoint-layout parameters, because two copies of the banks do not fit one 96 GB GPU. The packed banks are plain GPU tensors, not module parameters, so the offloader cannot move them.
- **No other runtime options yet.** CUDA graphs (`cuda_graph_config`), step caching (`cache_config`), an `attention_config` other than the default (the target picks its attention kernel per GPU), runtime LoRA, and `batching_config.max_batch_size` above 1 (one request is one call of one episode) are refused rather than ignored.
- **SM100 and SM120** (`SUPPORTED_SM_VERSIONS`). The MoE kernels below serve these GPUs. The ops would pick their SM100 kernels on SM103 and their SM120 kernels on SM121, but neither GPU has been validated, so the router does not claim them.

## Kernels per GPU

One target serves every supported GPU. The attention op and the MoE op pick their implementation from the device and the weights, and the tests compare each path with the op's torch reference.

| Work | SM100 | SM120 | Reference |
| --- | --- | --- | --- |
| Backbone attention ([window_attention.py](ops/window_attention.py)) | Compiled FlexAttention. FlexAttention's CuTe flash kernel runs it when the checkpoint selects `flash` and `flash_attn.cute` imports, with a block mask of 256-row query blocks and 128-token key blocks, since the kernel computes two 128-row query tiles per CTA. Otherwise the Triton kernel runs it with a 128x128 block mask. | Compiled FlexAttention on its Triton kernel with a 128x128 block mask, since the flash kernel takes no block-sparse mask on SM120. | SDPA with the dense window mask, off CUDA. |
| Routed experts ([moe.py](ops/moe.py), `select_moe_impl`) | `trtllm::bf16_moe_runner`, the trtllm-gen BF16 MoE ([moe_trtllm_gen.py](ops/moe_trtllm_gen.py)). | `trtllm::fused_moe`, the CUTLASS MoE on its SM80-style BF16 kernels ([moe_cutlass.py](ops/moe_cutlass.py)). | A torch loop over the experts, with a host sync per layer, for banks that no kernel takes. |

Expert selection (float32 sigmoid scores with a selection bias), the shared expert, the dense projections and the attention of the action expert (SDPA with dense masks) run in torch on every GPU. The MoE kernels round differently from the reference, and each kernel module documents where. FlexAttention compiles once per window length, so the warmup runs a first call and a later call before serving. With `torch_compile_config.enable_autotune` (the default), the MoE kernels pick their tactics for both windows during that warmup through the shared autotuner. The pipeline applies no `torch.compile` to the DiT: with `torch_compile_config.enable` it logs that the DiT runs eagerly.

## Policy layer

One request is one policy call, [`PraxisEpisode.step`](policy/episode.py), which turns an observation into the commands of one action chunk.

- **A call.** The episode encodes the context window with the VAE. The sampler denoises the video and the actions of the window together in Euler steps with text guidance, and the rig decodes the served chunk into commands. The pipeline returns them as `action` (`[1, rows, action_dim]`, float32) and as the rig's command dicts in `extras["commands"]`. With `return_video`, it also decodes the predicted video.
- **First and later calls.** The first call of an episode reads one frame per camera, the current one. Its window is one chunk, anchored on the current frame, and it returns a shorter chunk (21 rows instead of 24 with the published checkpoints). A later call carries the frames executed since the previous call plus the current one, and the executed frames become clean context. A shorter stack, or `reset_context`, restarts the context.
- **Episodes.** An [episode](policy/episode.py) keeps the context, the prompt and the call count. Its calls run one at a time, and call `k` draws its noise from `seed + k`. A call runs inside its episode's call scope (`PraxisEpisode.call`): one that fails before its output is built, the optional video decode included, leaves the episode as it was. The pipeline gives each request a new episode with the request's seed, so a request is always a first call; the warmup runs a first and a later call of one episode.
- **Rigs.** [rig_droid.py](policy/rig_droid.py) (one arm) and [rig_yam.py](policy/rig_yam.py) (two arms) tile the camera views into the model's canvas, turn state rows into proprio and decode actions into commands. The checkpoint's `embodiment` picks the rig. [settings.py](policy/settings.py) holds the camera keys and row layouts that `action_policy_spec` declares, and reads the checkpoint's sampler recipe.
- **Requests.** [request.py](policy/request.py) maps `extra_params` to the observation of the rig. An observation the rig cannot serve raises `ObservationError`, which the pipeline classifies as a client error.

## Declarations

`Praxis1Pipeline.action_policy_spec` declares the rig's cameras, state rows and command rows. `extra_param_specs` combines the observation parameters from `action_observation_param_specs` with the family's own request knobs, and `default_generation_params` holds the checkpoint's steps and video guidance. Read them from `VisualGen.action_policy_spec`, `VisualGen.extra_param_specs` and `VisualGen.default_params`.

`trtllm-serve` serves one call per request through `POST /v1/videos/sync`, with the observation in `extra_params` as nested lists. `images` declares `requires_tensor_output`, so the response is a safetensors payload holding `action` and, when the request sets `return_video`, `video`. The [serve test](../../../../../../tests/integration/defs/visual_gen/modeling_v2/praxis/praxis1/test_serve.py) runs these requests on a checkpoint.

## Dependencies

The family imports no V1 model code. The [dependency test](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/praxis/test_dependencies.py) pins every import from outside the family and every native op, file by file. Change it together with this section.

- **VisualGen runtime services.** The target uses `BasePipeline`, `ExtraParamSchema`, `PipelineOutput`, `CudaPhaseTimer`, `register_pipeline` and `PipelineComponent`, and the action policy declaration in [action_policy.py](../../../action_policy.py). The router takes a `DiffusionPipelineConfig` (a type-only import). The router and the MoE op read the SM version of the GPU they run on (the current device, and the expert banks' device) with torch, rather than `tensorrt_llm._utils.get_sm_version`, which reads device 0. The policy episode copies its noise to the GPU through `tensorrt_llm._utils.maybe_pin_memory`, as the repository's pinned-memory check requires. The target fetches the text encoder and VAE repositories with `tensorrt_llm.llmapi.utils.download_hf_model`, tunes the MoE kernels in its warmup under `tensorrt_llm._torch.autotuner.autotune`, and logs through `tensorrt_llm.logger`. The window attention op imports FlashAttention-4 through `tensorrt_llm._torch.cute_dsl_utils.load_flash_attn_cute_forward`, which first restores the CuTe DSL aliases that the pinned FlashAttention-4 and QuACK releases still read.
- **Third-party APIs.** transformers `Qwen3_5TextModel`, `AutoConfig` and `AutoTokenizer` (text encoder), diffusers `AutoencoderKLWan` (VAE), safetensors (checkpoint, text encoder and VAE readers), and torch FlexAttention under `torch.compile`. The flash kernel of FlexAttention needs `flash_attn.cute` from `flash-attn-4`; the window attention op imports it once and otherwise runs the Triton kernel.
- **V1 backend exceptions.** The MoE kernels reuse the MoE runners of the LLM PyTorch backend through their existing interfaces.

| V2 caller | V1 file and symbol | Reason for reuse |
| --- | --- | --- |
| [moe_cutlass.py](ops/moe_cutlass.py) `routed_experts` (SM120) | `trtllm::fused_moe` in [torch_custom_ops.py](../../../../custom_ops/torch_custom_ops.py), registered by importing `tensorrt_llm._torch.custom_ops`. It runs the C++ `FusedMoeRunner` ([moeOp.cpp](../../../../../../cpp/tensorrt_llm/thop/moe/cutlass/moeOp.cpp)). | A mature, model-agnostic grouped-GEMM MoE that takes precomputed top-k ids and weights and runs BF16 experts on SM120. |
| [moe_trtllm_gen.py](ops/moe_trtllm_gen.py) `routed_experts` (SM100) | `trtllm::bf16_moe_runner` in [trtllm_gen_custom_ops.py](../../../../custom_ops/trtllm_gen_custom_ops.py). It runs the C++ `Bf16MoERunner` ([bf16Moe.cpp](../../../../../../cpp/tensorrt_llm/thop/moe/trtllmGen/bf16Moe.cpp)). | The trtllm-gen BF16 MoE cubins of the SM100 family, which take precomputed top-k ids and weights. |
| [moe_trtllm_gen.py](ops/moe_trtllm_gen.py) `pack` | `trtllmgen_maybe_get_cached_w3_w1_permute_indices` and `trtllmgen_maybe_get_cached_w2_permute_indices` in [quantization.py](../../../../moe/fused_moe/quantization.py) | The row interleave for the fused SwiGLU and the epilogue row shuffle that the cubins expect. Reusing them keeps the weight layout the same as the LLM MoE feeds the runner. |
| [moe_trtllm_gen.py](ops/moe_trtllm_gen.py) `routed_experts` | `RoutingMethodType` in [routing.py](../../../../moe/fused_moe/routing.py) | Selects the token permutation kernels of the runner. With precomputed top-k it changes no weight. |

Both custom ops choose their GEMM tactics through the shared `AutoTuner` ([autotuner.py](../../../../autotuner.py)), which the warmup runs. The torch reference of each op has no V1 dependency.

## Test a change

Praxis-1 [unit tests](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/praxis/) mirror the family: `ops/`, `components/`, `policy/` and `praxis1/`, with the router, checkpoint and dependency tests at the top. Op tests compare each kernel path with its torch reference and skip on GPUs the kernel does not serve, so run them on an SM100-family GPU and on an SM120 GPU. A test that reads a published checkpoint resolves it under `LLM_MODELS_ROOT` and fails when it is missing. The [checkpoint tests of the target](../../../../../../tests/integration/defs/visual_gen/modeling_v2/praxis/praxis1/) run policy calls on the released checkpoints through the public API, and quality gates against reference outputs belong next to them. The [example test](../../../../../../tests/integration/defs/examples/visual_gen/test_visual_gen_praxis.py) runs the example.

CI finds the family through [pipeline_registry.py](pipeline_registry.py). The [VisualGen CI rule](../../../../../../jenkins/scripts/cbts/cbts/rules/visual_gen.py) reads the targets that `route` returns. A change under `praxis1/` selects that target's unit and quality tests. A change elsewhere in the family selects the mirrored unit tests and the tests of the targets that import it. Any change to a family source file adds `test_dependencies.py`. CI runs only the tests that a test-db list registers. A `torch.ops` call has no Python import edge to its provider, so map such native dependencies in the CI rule, as it does for the GEMM providers of H3. [Test a change in V2](../../README.md#test-a-change)

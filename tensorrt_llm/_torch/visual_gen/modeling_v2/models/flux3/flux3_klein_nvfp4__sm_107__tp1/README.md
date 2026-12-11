<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FLUX.3-klein NVFP4 on one SM107 GPU

This target (`flux3_klein_nvfp4__sm_107__tp1`) serves `black-forest-labs/flux-3-image-klein` (`Flux3DistilledModularPipeline`) with its pre-quantized `variants/nvfp4` transformer on one SM107 (Rubin) GPU. It computes what [V1](../../../../models/flux3/) computes there, with V1's Prims-TS NVFP4 QKV, packing, scales and order, and adds fused kernels. Each reproduces V1's values bit for bit (the fused gate_up at the same GEMM tactic) except the fused AdaLN quantize, which differs only by rounding.

| Precision | Blocks |
| --- | --- |
| Static NVFP4 | `content_mode_blocks.image.1-4`, `content_mode_blocks.image_cond.0-4`, `single_blocks.0-23` |
| BF16 | `content_mode_blocks.image.0`, `single_blocks.24-27`, `txt_mode_blocks`, embedders, modulations, output layer |

**Klein Base mode.** `black-forest-labs/flux-3-image-klein-base` (`Flux3ModularPipeline`) is the same DiT and layout without the flow map. `Flux3KleinBaseNvfp4Sm107Tp1Pipeline` and `Flux3KleinBaseTransformer` subclass the klein classes and run V1 `Flux3Pipeline`'s sampler: by default 50 steps and classifier-free guidance 3.5 (`uncond + scale * (cond - uncond)`, as V1's `_guide`) over the prompt and negative prompt, packed as two samples, with the text and reference streams computed once per request. The pipeline logs `FLUX.3 sm_107 target: Klein Base mode` once when it is built.

## Run the target

Set `TLLM_VISUALGEN_MODELING2_FLUX3` on every worker before startup and run from the repository root. For Klein Base, pass a `flux-3-image-klein-base` checkpoint to `--model`.

```bash
TLLM_VISUALGEN_MODELING2_FLUX3=1 python examples/visual_gen/models/flux3.py \
    --model /path/to/flux-3-image-klein \
    --visual_gen_args examples/visual_gen/configs/flux3-fp4-1gpu.yaml
```

| `TLLM_VISUALGEN_MODELING2_FLUX3` | Pipeline |
| --- | --- |
| unset, `0`, `off` | V1. Nothing of V2 beyond `routing.py` is imported. |
| `1`, `auto` | The device's V2 target (this one on SM107) where it claims the deployment, otherwise V1 with a log line saying why. |
| `require` | The device's V2 target, or a `ValueError` saying why it declined. |

The [router](../routing.py) (`route`, and `route_base` for Klein Base) picks this target only with compute capability 10.7, `pipeline_config.variant: nvfp4` in the layout above, `attention_config.backend: VANILLA` without `quant_attention_config` or sparse attention, the default `torch_compile_config` (`enable: true`, `enable_fullgraph: false`), every parallel size 1, and no runtime LoRA, step caching, CPU offload, NVFP4 VAE convs or dynamic weight quantization. CUDA graphs and `pipeline_config.vae_mode` are not routing inputs. The sm_120 target's FLASHINFER FP8 Q/K/V recipe raises instead of falling back. Each worker logs `building the V2 target` with the class it builds.

Klein Base reaches `route_base` through `_route_klein_base` in V1's [`pipeline_flux3.py`](../../../../models/flux3/pipeline_flux3.py), the target's only V1 edit.

## Levers

[`levers.py`](levers.py) reads `TLLM_FLUX3_SM107_LEVERS` once, when the pipeline is built. Unset or empty runs `levers.DEFAULT`, and `none` turns every lever off. Any other value lists lever names and the groups `default` and `lossless`, and exactly those run: `default,graph_copy_skip` adds one lever. An unknown name raises. The pipeline logs its levers, for example `FLUX.3 sm_107 target levers: text_rms_norm (default)`.

| Lever | Default | What it does | Output |
| --- | --- | --- | --- |
| `text_rms_norm` | On | Text-encoder RMSNorms run the family's [`text_rms_norm`](../ops/norm/text_rms_norm.py) op, and warmup captures the compiled encoder as one CUDA graph per warmup text window, even with `cuda_graph_config.enable: false`. Costs about 35 to 40 s of warmup and 0.2 to 0.3 GiB per process. bf16 pipelines only: the default drops it for another dtype, and naming it there raises. The family op declares SM_120 only; `test_flux3_klein_sm107_v1_parity.py` checks it on SM107 against V1's encoder. | Bitwise: a graph is kept only if its replay equals eager. |
| `copy_removals` | Off | Builds the text context with one `torch.cat` and lets the output layer skip one copy. | Bitwise by design |
| `edit_cuda_graph` | Off | Runs image edits under the transformer CUDA graph of their packed layout. | Bitwise by design, no GPU byte check |
| `graph_copy_skip` | Off | Skips the copies of step-invariant inputs on CUDA graph replays after a request's first step. | Bitwise by design, no GPU byte check |

`lossless` is all four. `edit_cuda_graph` and `graph_copy_skip` act only with transformer CUDA graphs.

The fused AdaLN quantize is not a lever. It is on by default, and `TLLM_FLUX3_SM107_FUSED_ADALN=0`, read when the blocks are prepared at load, keeps the compiled unfused steps, which are bitwise V1.

## Fused kernels and fast paths

The target's ops register under `torch.ops.vg_flux3_flux3_klein_nvfp4_sm_107_tp1`. Each module docstring gives the op's arithmetic, exactness and fallbacks. The family's `adaln_nvfp4` op is declared for SM_120 only and keeps the sm_120 block's BF16 rounding points, so this target has its own.

| Op | Replaces | Exactness | Falls back to |
| --- | --- | --- | --- |
| [`gate_up_swiglu_nvfp4`](ops/gate_up_swiglu_nvfp4.py), CuTe DSL | NVFP4 blocks' gate_up GEMM, SwiGLU and down's NVFP4 quantize | Bitwise the stock pair at the same GEMM tactic. Reads a row-paired weight copy built at load. | `nvfp4_gemm` + `swiglu_nvfp4_quantize` |
| [`qk_norm_rope_bf16`](ops/qk_norm_rope_bf16.py), Triton | BF16 blocks' QK RMSNorm + RoPE, at least 1024 rows | Bitwise, self-checked against the CUDA op before first use | `fused_dit_qk_norm_rope` |
| [`adaln_nvfp4_quantize`](ops/adaln_nvfp4.py), Triton | NVFP4 blocks' LayerNorm, adaLN modulate and shared NVFP4 quantize | Rounding only, from another FP32 summation order | Eager `_stock` (not bitwise V1), per call, and for every call after a failed compile or launch |
| [`transformer.py`](transformer.py) | RoPE tables rebuilt in every NVFP4 block call, the per-sample attention copy, serial text stream | Bitwise: tables built once per request, one-sample SDPA output used as is, text stream on a side CUDA stream | The per-call path where a call does not fit; the serial text stream under autotuning, graph capture and tracing |

## V1 dependencies

[`test_flux3_v1_dependencies.py`](../../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/test_flux3_v1_dependencies.py) lists each VisualGen and TensorRT-LLM import with its V2 caller and reason (`V1_EXCEPTIONS` for VisualGen, `SM107_TRTLLM_IMPORTS` for the rest of TensorRT-LLM) and fails on any unlisted one. It does not track the last two rows. Modules are under `tensorrt_llm/_torch/`, callers are relative to this directory, and private symbols are in **bold**.

| Module | Symbols | Caller | Use |
| --- | --- | --- | --- |
| `visual_gen/models/flux3/pipeline_flux3.py` | `DEFAULT_SIZE`, `MAX_REFERENCES`, `PATCH_SIZE`, `WARMUP_TEXT_WINDOWS`, `Flux3References`, `ReferenceInput`, `load_reference_images`, `preprocess_references`, `flux3_scheduler`, `set_flux3_timesteps`, **`_prepare_image_ids`**, **`_prepare_text_ids`**, **`_patchify_latents`**, **`_unpatchify_latents`** | `pipeline.py` | Request contract, references, position ids, latent (un)patchify, scheduler |
| `visual_gen/models/flux3/pipeline_flux3.py` | `HIDDEN_STATE_LAYERS`, `PADDING_POSITION_ID`, `TEXT_MAX_TOKENS`, `padded_text_length`, `trim_for_text` | `text_encoder.py` | Text conditioning |
| `visual_gen/models/flux3/pipeline_flux3.py` | `Flux3DistilledPipeline`, `Flux3Pipeline`, imported lazily | `../routing.py` | V1 pipelines that routing falls back to |
| `visual_gen/models/flux3/packed.py` | `pack`; `Layout`, `Bounds`, `bounds` | `pipeline.py`; `transformer.py` | Packed image, reference and text layout |
| `visual_gen/models/flux3/fast_vae` | `build_flux3_vae`, `Flux3VAE`, `DEFAULT_VAE_MODE`, `check_vae_mode` | `pipeline.py` | VAE modes, V1's default unless `vae_mode` is set |
| `visual_gen/models/flux3/transformer_flux3.py` | `Flux3TransformerConfig`; `flux3_timestep_embedding`, **`_expand_rows`**, **`_select_rows`**; `swap_norm_out_halves` | `pipeline.py`; `transformer.py`; `weights.py` | Config reader, timestep embedding, per-sample rows, output-norm row order |
| `visual_gen/models/flux3/fused_gemm_common.py`, `visual_gen/prims_ts` | Both modules, and from `prims_ts`: `config_for`, `device_supported`, `m_bucket`, `nvfp4_qkv_available`, `token_positions` | `transformer.py`, `pipeline.py` (`prims_ts`) | Fused-GEMM switch and eligibility, Prims-TS tactics, M buckets and tuning contexts. `fused_gemm_common` also loads `modules/linear.py`. |
| `visual_gen/models/flux/pos_embed_flux.py`, `visual_gen/attention/attention.py` | `FluxPosEmbed`, `apply_rotary_emb` | `transformer.py` | RoPE tables, rotation in the three-GEMM QKV fallback |
| `modules` | `layer_norm.LayerNorm`, `swiglu.swiglu`, `low_m_gemm.apply_low_m_gemm`, **`low_m_gemm._should_apply_low_m_gemm`**, `multi_stream_utils.forks_now`, `multi_stream_utils.private_stream`, **`multi_stream_utils._record_stream`** | `transformer.py` | Block norms, BF16 SwiGLU, BF16 projections outside the blocks dispatched as V1's `Linear`, text-stream overlap |
| `autotuner.py` | `AutoTuner` | `pipeline.py` | V1's warmup tuning pass |
| CuTe DSL, imported only with the Rubin kernels | `kernels.rubin.dense_blockscaled_gemm_persistent.Sm107BlockScaledPersistentDenseGemmKernel`, `kernels.blackwell.utils.make_ptr`, `custom_ops.cute_dsl_custom_ops.get_max_activate_clusters`, `cute_dsl_utils.IS_CUTLASS_DSL_RUBIN_AVAILABLE` | `ops/gate_up_swiglu_nvfp4.py`, `ops/_gate_up_swiglu_nvfp4_kernel.py` | Fused gate_up kernel |
| Stock ops, called as V1 calls them | `torch.ops.trtllm`: `tunable_fp4_quantize`, `nvfp4_gemm`, `swiglu_nvfp4_quantize`, `silu_and_mul` (through `swiglu`), `fused_dit_qk_norm_rope`, `block_scale_interleave`; FlashInfer `prims_ts.gemm.prepare_fp4_qkv_qknorm_rope`, wrapped as the target op `prims_ts_nvfp4_qkv` | `transformer.py`, `weights.py`, the `ops/` fallbacks | V1's kernels and the fused ops' fallbacks |
| PyTorch | **`torch._inductor.runtime.triton_helpers.libdevice`** | `ops/adaln_nvfp4.py` | `rsqrt` in the fused AdaLN kernel, as in Inductor's LayerNorm and the family's sm_120 AdaLN kernel |

## Test a change

CPU tests (`l0_cpu.yml`) are in the [FLUX.3 unit tests](../../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/): `test_flux3_routing.py`, `test_flux3_v1_dependencies.py`, `test_flux3_v1_parity.py`, `test_flux3_sm107_fast_paths.py` and `test_flux3_sm107_base_mode.py`. The SM107 GPU tests (`l0_gr100.yml`, post-merge) are the [target's op and block tests](../../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/flux3_klein_nvfp4__sm_107__tp1/) and the [LPIPS gate against V1](../../../../../../../tests/integration/defs/visual_gen/modeling_v2/flux3/flux3_klein_nvfp4__sm_107__tp1/test_quality.py): `test_flux3_klein_sm107_lpips_against_v1` (`example`, `cuda_graph`, `vae_exact`) and `test_flux3_klein_base_sm107_lpips_against_v1_base` (`example`), at 512 x 512 with bound 0.1. Each test module's docstring says what it checks.

Check a changed op against its stock op and its reference in its op test. With the fused AdaLN quantize off, every block must stay bitwise V1 in `test_flux3_klein_sm107_v1_parity.py`. Add each new V1 or TensorRT-LLM import to the dependency test. CI does not run Klein Base with transformer CUDA graphs.

## Measured

One SM107 GPU, all optimizations and the `lossless` levers on, against V1 on the same GPU: median generation time, CUDA graphs off, `vae_mode: exact`. FLUX.3-klein runs 16 steps; Klein Base runs 50 steps with guidance 3.5.

| Model | Speedup, 1024² T2I / I2I | Speedup, 2048² T2I / I2I | Worst T2I LPIPS vs V1 |
| --- | --- | --- | --- |
| FLUX.3-klein | 1.201x / 1.138x | 1.078x / 1.043x | 0.0831 |
| Klein Base | 1.134x / 1.110x | 1.054x / 1.020x | 0.1620 |

LPIPS (AlexNet) is over four prompts per mode (Klein Base: ten images), seed 42. The T2I differences come from the fused AdaLN quantize's rounding: with it off, T2I is at most 1.1e-05 from V1. Klein Base's worst is the same text-rendering image in every pair, and its T2I means are 0.040 (1024²) and 0.056 (2048²). The CI bound of 0.1 applies at 512².

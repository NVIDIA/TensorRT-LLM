# VisualGen Quantized Attention (Beta)

```{note}
This feature is in **beta** stage. APIs, supported models, and optimization options are actively evolving and may change in future releases.
```

- [Overview](#overview)
  - [Recipes](#recipes)
  - [Choosing and Tuning a Recipe](#choosing-and-tuning-a-recipe)
  - [Configuration Surface](#configuration-surface)
- [QK16PV8 Attention Kernels in the CUTEDSL Backend](#qk16pv8-attention-kernels-in-the-cutedsl-backend)
- [SageAttention in the `TRTLLM` backend](#sageattention-in-the-trtllm-backend)
- [VC-Attention in the `TRTLLM` backend](#vc-attention-in-the-trtllm-backend)
- [FP8 and MXFP8 in the cuDNN Backend](#fp8-and-mxfp8-in-the-cudnn-backend)
- [MXFP8 and NVFP4 in the `CUTEDSL` and `FlashInfer` backends](#mxfp8-and-nvfp4-in-the-cutedsl-and-flashinfer-backends)
- [DeCo-Attention in the `CUTEDSL` backend](#deco-attention-in-the-cutedsl-backend)
  - [Tuning DeCo-Attention](#tuning-deco-attention)
- [PLP Attention in the `CUTEDSL` backend](#plp-attention-in-the-cutedsl-backend)
- [Layer and step exclusions](#layer-and-step-exclusions)
- [Interaction With Other Features](#interaction-with-other-features)

## Overview

Visual generation models spend a large fraction of each denoising step inside attention, and every step is a full-context pass rather than an autoregressive decode. Quantized attention lowers the precision of the tensors the attention kernel itself consumes (Q, K, V), so that BMM1 (`Q·Kᵀ`) and/or BMM2 (`P·V`) run on narrower Tensor Core instructions. This is orthogonal to `VisualGenArgs.quant_config`, which quantizes the linear layers' *weights*: quantized attention quantizes *activations* inside the attention op and leaves the checkpoint untouched, so it needs no calibrated checkpoint and can be switched on for any supported model.

Quantized attention is configured through `VisualGenArgs.attention_config.quant_attention_config`.

### Recipes

A recipe names its algorithm and its Q/K and V formats. The Fields column lists the other fields the recipe takes and their accepted values. `AttentionConfig` validates the combination against the selected backend at construction time.

| Backend | `qk_dtype` | `v_dtype` | Fields | Common name |
|---|---|---|---|---|
| `TRTLLM` | `int8` | `fp8` | `(q_block_size, k_block_size)`: `(2, 16)` | SageAttention (INT8 QK) for Hopper (`algorithm: sage_attention`) |
| `TRTLLM` | `int8` | `fp8` | `(q_block_size, k_block_size)`: `(1, 1)`, `(1, 4)`, `(1, 16)` | SageAttention (INT8 QK) for B200/GB200 (`algorithm: sage_attention`) |
| `TRTLLM` | `fp8` | `fp8` | `(q_block_size, k_block_size)`: `(1, 1)`, `(1, 4)`, `(1, 16)` | SageAttention (FP8 QK) for Blackwell (`algorithm: sage_attention`) |
| `TRTLLM` | `bf16` | `fp8` | — | PrimTS QK16PV8 for Blackwell (`TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `fp8` | `fp8` | — | PrimTS FP8 for Blackwell (`TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `fp8` | `fp8` | — | trtllm-gen dense FP8 for Rubin (SM107), no environment variable needed |
| `TRTLLM` | `bf16` | `fp8` | `repair_budget`: `[0, 1)` | VC-Attention-QK16 for Blackwell, V as E4M3 tile residuals with per-channel scales (`algorithm: vc_attention`, `TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `fp8` | `fp8` | `repair_budget`: `[0, 1)` | VC-Attention-QK8 for Blackwell, Hadamard-rotated E4M3 Q/K scaled per 128 tokens and the same V treatment (`algorithm: vc_attention`, `TLLM_FMHA_LIBS=+prims_ts`) |
| `CUDNN` | `fp8` | `fp8` | — | cuDNN FP8 |
| `CUDNN` | `mxfp8` | `mxfp8` | — | cuDNN MXFP8 |
| `CUTEDSL` | `bf16` | `fp8` | — | QK16PV8 |
| `CUTEDSL` | `mxfp8` | `fp8` | `v_scale_granularity`: `per_tensor`, `per_channel` | MXFP8 Q/K |
| `CUTEDSL` | `nvfp4` | `fp8` | `v_scale_granularity`: `per_tensor`, `per_channel` | NVFP4 Q/K |
| `CUTEDSL` | `nvfp4` (default) or `mxfp8` (SM100/SM103/SM107) | `fp8` (default) or `nvfp4` (SM120 only) | `q_channels`, `k_channels` in nonnegative multiples of 16 or `null`<br>`basis`: `"shared"` (default), `"separate"`<br>`qk_smoothing`: `false` (default) or `true`<br>`q_sample_rate`, `k_sample_rate` in (0, 1]<br>`min_sample_rows` ≥ 1 (integer) | DeCo-Attention (`algorithm: deco_attention`). See [`DeCoQuantAttentionConfig` field defaults](#configuration-surface). |
| `CUTEDSL` | `nvfp4` | `fp8` | — | PLP attention with paired NVFP4 Q/K for B200/GB200 and B300/GB300 (`algorithm: plp_attention`) |
| `CUTEDSL` | `fp6` | `fp8` | — | PLP attention with FP6 Q/K for B200/GB200 and B300/GB300 (`algorithm: plp_attention`) |
| `CUTEDSL` | `fp8` | `fp8` | — | PLP attention with FP8 Q/K for B200/GB200 and B300/GB300 (`algorithm: plp_attention`) |
| `FLASHINFER` | `mxfp8` | `fp8` | — | MXFP8 Q/K |
| `FLASHINFER` | `nvfp4` | `fp8` | — | NVFP4 Q/K |
| `FLASHINFER` | `nvfp4` | `nvfp4` | — | NVFP4 Attention |

A dash marks a recipe that takes nothing beyond `algorithm`, `qk_dtype` and `v_dtype`. On the `TRTLLM` backend, SageAttention (`algorithm: sage_attention`) quantizes per block, and the per-tensor recipes run on the PrimTS FMHA library, which `TLLM_FMHA_LIBS=+prims_ts` enables. On SM107, the per-tensor FP8 recipe's self-attention runs on the trtllm-gen dense FP8 kernels instead, with no FMHA library to enable. Those kernels serve self-attention only and return no LSE, so the cross-attention layers and context-parallel (Attention2D, Ring) layers run the same recipe on the `CUDNN` backend, and cross-attention calls that pass a key padding mask run unquantized on `VANILLA`. Sparse attention (for example SkipSoftmax) is not supported with this recipe on SM107. VC-Attention (`algorithm: vc_attention`) fixes its scaling granularities as part of the recipe, see [VC-Attention in the `TRTLLM` backend](#vc-attention-in-the-trtllm-backend).

### Choosing and Tuning a Recipe

Choose a quantized-attention recipe by output quality first. Establish an unquantized quality baseline, then evaluate each compatible recipe with representative prompts, input media, resolutions, and fixed seeds. Quantization sensitivity varies by model, so do not assume that a recipe validated for one model will preserve quality for another.

Video quality is generally more sensitive to BMM1 accuracy than BMM2 accuracy, so preserving Q/K precision is the most conservative starting point:

- QK16PV8 keeps Q/K in BF16 and only quantizes V, making it the most conservative quantized-attention recipe.
- On B200/GB200, SageAttention with INT8 Q/K typically matches QK16PV8 quality while delivering higher end-to-end throughput.
- On B300/GB300, start with MXFP8 when optimizing the quality-throughput balance. SageAttention with FP8 Q/K remains an alternative when the `TRTLLM` backend is preferred for the surrounding workload.
- For SageAttention (`algorithm: sage_attention`) with INT8 Q/K, the default `(2, 16)` or `(1, 16)` block-size recipes works well for most cases. Use `(1, 4)` when video quality is not satisfactory.
- The `CUDNN` backend requires Q/K and V to use the same format. Use `fp8` for per-tensor scaling or `mxfp8` for block scaling.
- For VC-Attention (`algorithm: vc_attention`), `repair_budget: 0.005` (0.5% of the tokens as repair rows) runs faster than the default tile means at unchanged quality; `0.005` to `0.02` is the useful range.
- For `CUTEDSL` MXFP8 or NVFP4 recipes, `v_scale_granularity: per_channel` uses a separate V scale per head and channel, while `v_scale_granularity: per_tensor` uses one tensor-wide V scale. Try the per-channel variant when the tensor-wide scale loses quality.
- DeCo-Attention (`algorithm: deco_attention`) defaults to NVFP4 Q/K with FP8 PV and a shared compensation basis on all supported GPUs. It also takes `basis: separate`, `qk_smoothing: true` and, on SM100/SM103/SM107, MXFP8 Q/K. See [Tuning DeCo-Attention](#tuning-deco-attention) for quality and latency trade-offs.

After a recipe meets the quality target, benchmark its end-to-end throughput with the production workload.

### Configuration Surface

#### Common fields (all attention configs)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `algorithm` | `"default" \| "sage_attention" \| "vc_attention" \| "deco_attention" \| "plp_attention"` | `"default"` | Selects the config class. `default` (or unset) uses `QuantAttentionConfig`; the other values select an algorithm-specific config class below. |
| `qk_dtype` | `"bf16" \| "fp6" \| "fp8" \| "int8" \| "mxfp8" \| "nvfp4"` | config-dependent | Q/K format for BMM1. `QuantAttentionConfig`: `"bf16"` (default), `"fp8"`, `"mxfp8"`, `"nvfp4"`; `SageQuantAttentionConfig`: `"int8"` or `"fp8"` (unset resolves to GPU recommendation: `int8` on SM90/SM100, `fp8` on SM103); `VCQuantAttentionConfig`: `"bf16"` or `"fp8"`; `DeCoQuantAttentionConfig`: `"nvfp4"` (default) or `"mxfp8"` (SM100/SM103/SM107); `PlpQuantAttentionConfig`: `"nvfp4"`, `"fp6"` or `"fp8"` (required, no default). |
| `v_dtype` | `"fp8" \| "mxfp8" \| "nvfp4"` | `"fp8"` | V format for BMM2. `SageQuantAttentionConfig`, `VCQuantAttentionConfig` and `PlpQuantAttentionConfig` use `"fp8"`; `DeCoQuantAttentionConfig` accepts `"fp8"` on all supported GPUs and `"nvfp4"` on SM120 only. |
| `ignore` | list of strings | `[]` | Attention module paths that keep native BF16/FP16 at every step. Uses the same patterns as Linear exclusions. |
| `ignore_steps` | list of integers ≥ 0 | `[]` | Denoising steps that use native BF16/FP16 attention for every layer (step 0 is the first step). |

#### Default dense recipes (`QuantAttentionConfig`, `algorithm: default`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `v_scale_granularity` | `"per_tensor" \| "per_channel"` | `"per_tensor"` | Granularity of the V scale: one tensor-wide V scale, or one scale per head and channel. Applies only to `CUTEDSL` MXFP8 and NVFP4 recipes; other recipes fix their V scale. |

#### SageAttention (`SageQuantAttentionConfig`, `algorithm: sage_attention`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `q_block_size` | int ≥ 1 | unset | Q tokens per quantization block (unset resolves to 2 on SM90, 1 on SM100/SM103). |
| `k_block_size` | int ≥ 1 | unset | K tokens per quantization block (unset resolves to 16). |
| `smooth_k` | bool | `False` | Subtract the per-channel K mean before quantizing K. |
| `smooth_v` | bool | `False` | Subtract the per-channel V mean before quantizing V and add it back to the output. Requires PrimTS kernels; see [SageAttention in the `TRTLLM` backend](#sageattention-in-the-trtllm-backend). |

#### VC-Attention (`VCQuantAttentionConfig`, `algorithm: vc_attention`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `repair_budget` | float in `[0, 1)` | `0.0` | Fraction of tokens appended as V repair rows instead of restoring tile means (`0` restores tile means). |

#### DeCo-Attention (`DeCoQuantAttentionConfig`, `algorithm: deco_attention`)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `q_channels` | int ≥ 0, multiple of 16, or `null` | `null` | Compensation channels for the Q-residual term (`null` selects the GPU/`qk_dtype` default; `0` drops the term). |
| `k_channels` | int ≥ 0, multiple of 16, or `null` | `null` | Compensation channels for the K-residual term (`null` selects the GPU/`qk_dtype` default; `0` drops the term). |
| `basis` | `"shared" \| "separate"` | `"shared"` | `shared`: one basis from the trace-normalized Q + K Gram sum; `separate`: the Q-residual basis from the K Gram matrix and the K-residual basis from the Q Gram matrix. |
| `qk_smoothing` | bool | `False` | Fuse K-smoothing (subtracting sampled K channel mean) and per-channel RMS Q/K equalization (clamped to `[1/32, 32]`) before Hadamard rotation. |
| `q_sample_rate` | float in `(0, 1]` | `1/64` | Fraction of the sequence length used for the Q Gram sample budget. |
| `k_sample_rate` | float in `(0, 1]` | `1/64` | Fraction of the sequence length used for the K Gram sample budget. |
| `min_sample_rows` | int ≥ 1 | `1024` | Minimum sample budget per Gram matrix. |

#### PLP attention (`PlpQuantAttentionConfig`, `algorithm: plp_attention`)

`PlpQuantAttentionConfig` has no fields of its own. It takes the common fields, with `qk_dtype` required.

To migrate a configuration from an earlier release:

- For VC-Attention, replace `vc_attention: true` with `algorithm: vc_attention` (`VCQuantAttentionConfig` in Python) and rename `vc_repair_budget` to `repair_budget`. Remove any explicit block-size fields because the algorithm fixes their values.
- For DeCo-Attention, replace `deco_attention: true` with `algorithm: deco_attention` (`DeCoQuantAttentionConfig` in Python) and remove any explicit block-size fields.
- On `TRTLLM`, a recipe with nonzero `q_block_size` and `k_block_size` and neither legacy flag enabled uses SageAttention. Add `algorithm: sage_attention` (`SageQuantAttentionConfig` in Python) and keep the Q and K block sizes. Remove `v_block_size` because SageAttention always uses per-channel V scaling.
- For other recipes, use the default recipe (`QuantAttentionConfig` in Python). For `CUTEDSL` MXFP8 and NVFP4 recipes, first replace `v_block_size: 1` with `v_scale_granularity: per_channel`. Then remove any remaining legacy block-size fields.

Remove any remaining `vc_attention`, `deco_attention`, and `vc_repair_budget` fields, including values set to `false` or `0.0`. Keep `smooth_k` and `smooth_v` only for SageAttention.

Routing (`tensorrt_llm/_torch/visual_gen/attention/backends/utils.py`) forwards the validated `quant_attention_config` into the backend constructor: `TrtllmAttention` for `TRTLLM`, `CuDNNAttention` for `CUDNN`, `FlashInferAttention` for `FLASHINFER`, and for `CUTEDSL` the dense `CuTeDSLAttention` FMHA backend, `DeCoAttention` for a `DeCoQuantAttentionConfig`, or `PlpAttention` for a `PlpQuantAttentionConfig`.

## QK16PV8 Attention Kernels in the CUTEDSL Backend

**What it does.** Q and K stay in BF16, so BMM1 runs at full input precision. Only V is quantized to FP8 e4m3, so BMM2 runs on FP8 Tensor Cores.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, QuantAttentionConfig

args = VisualGenArgs(
    model="<path_or_hf_id>",
    attention_config=AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=QuantAttentionConfig(
            qk_dtype="bf16",
            v_dtype="fp8",
        ),
    ),
)
```

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    qk_dtype: bf16
    v_dtype: fp8
```

## SageAttention in the `TRTLLM` backend

**What it does.** SageAttention quantizes all three tensors with fine-grained scales, so both BMM1 and BMM2 run in low precision:

- **Q and K** are quantized to INT8 or FP8 e4m3 with one scale per *token block* per head. The block size is `q_block_size` for Q and `k_block_size` for K, measured in tokens along the sequence axis; a larger K block amortizes more scales but is coarser.
- **V** is quantized to FP8 e4m3 with one scale per head per channel.

**Requirements and behavior.**

- SageAttention is supported on H100/H200/H800/H20, B200/GB200, and B300/GB300 GPUs.
- On H100/H200/H800/H20, only one recipe with fixed `qk_dtype: "int8"` is supported.
- On B200/GB200, it is recommended to use the `qk_dtype: "int8"` recipes.
- On B300/GB300, use `qk_dtype: "fp8"` and evaluate output quality because it can be less accurate than the INT8 Q/K recipe on B200/GB200.
- `smooth_v` needs a kernel that adds the V mean back to the output. The PrimTS kernels behind VSA and SOL do; with `smooth_v`, dense attention calls (dense layers and timesteps, or a dense model) also run on PrimTS where their shape allows. No other kernel adds the mean back, so a call PrimTS cannot serve fails with an error that names the PrimTS library instead of running without the mean. PrimTS runs on B200/GB200 and B300/GB300 only, so H100/H200/H800/H20 reject `smooth_v`.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, SageQuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="TRTLLM",
        quant_attention_config=SageQuantAttentionConfig(
            qk_dtype="int8",
            v_dtype="fp8",
            q_block_size=1,
            k_block_size=16,
        ),
    ),
)
```

```yaml
attention_config:
  backend: TRTLLM
  quant_attention_config:
    algorithm: sage_attention
    qk_dtype: int8
    v_dtype: fp8
    q_block_size: 1
    k_block_size: 16
```

For Hopper SageAttention, set `q_block_size` to `2`.

## VC-Attention in the `TRTLLM` backend

**What it does.** VC-Attention ([arXiv 2609.15810](https://arxiv.org/abs/2609.15810)) quantizes V around its tile means on the PrimTS FMHA library:

- **V** is stored per 128-token K/V tile as a bf16 mean plus E4M3 residuals with one scale per head and channel; the kernel adds the mean back inside the softmax. A k-means permutation groups similar value rows into the same tile.
- **Q and K** stay bf16 under VC-Attention-QK16 (`qk_dtype: bf16`). Under VC-Attention-QK8 (`qk_dtype: fp8`) they are Hadamard-rotated E4M3 with one scale per 128-token block.
- **V-Smooth schedule.** Grouping and demeaning run over the first quarter of the denoising steps, regrouping every fourth step; later steps run plain per-channel E4M3 V. The pipeline publishes the step, so the window follows the sampler's step count.
- **Repair rows.** `repair_budget` replaces the tile means by appending that fraction of the tokens with the largest residual as extra K/V rows. `0.005` is faster than the means at unchanged quality.

**Requirements and behavior.**

- B200/GB200 and B300/GB300 with `TLLM_FMHA_LIBS=+prims_ts`; other GPUs and backends reject the recipe.
- Separate Q, K and V, equal head counts, head dimension 128, dense mask. Not composable with `sparse_attention_config`.
- With CUDA graphs the V-Smooth phase is a graph key, so regrouping, smoothing and plain steps replay separate graphs.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, VCQuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="TRTLLM",
        quant_attention_config=VCQuantAttentionConfig(
            qk_dtype="fp8",
            v_dtype="fp8",
            repair_budget=0.005,
        ),
    ),
)
```

```yaml
attention_config:
  backend: TRTLLM
  quant_attention_config:
    algorithm: vc_attention
    qk_dtype: fp8
    v_dtype: fp8
    repair_budget: 0.005
```

## FP8 and MXFP8 in the cuDNN Backend

**What it does.** The `CUDNN` backend uses cuDNN fused SDPA. Its quantized recipes use the same format for BMM1 and BMM2:

- **FP8** quantizes Q, K, and V to FP8 e4m3 with one scale per tensor.
- **MXFP8** applies block scaling to Q/K along the head dimension and to V along the sequence dimension.

Omit `quant_attention_config` to use the same backend for unquantized FP16 or BF16 attention.

**Requirements and behavior.**

- Quantized cuDNN attention runs on SM100, SM103, and SM107 Blackwell GPUs (`fp8` and `mxfp8`) and on SM120 GPUs such as RTX PRO 6000 Blackwell (per-tensor `fp8` only; MXFP8 is not validated on SM120). On SM120 the backend uses the cuDNN Frontend FROST FP8 engine (cuDNN Frontend 1.28 or later), which Frontend gates behind `CUDNN_FRONTEND_ENABLE_FROST_ENGINES`. The backend sets that variable only while it builds the FP8 attention graph and restores it afterwards. If you set it yourself to a truthy value, your value is kept; setting it to `0` makes the backend raise an error. FROST compiles its kernels the first time an attention shape is seen, so the first request at a new shape is much slower (about 457 s versus 42 s in a Wan2.2 test on RTX PRO 6000); later requests run at full speed. The `modeling_v2` cuDNN runner (`TLLM_VISUALGEN_MODELING2_H3=1`) does not yet have this SM120 handling and still requires SM100, SM103, or SM107.
- The cuDNN backend requires cuDNN 9.1 or later. MXFP8 additionally requires cuDNN 9.21 or later.
- Quantized attention supports head dimensions of 32, 64, 96, and 128.
- Self-attention, cross-attention, MHA, GQA, MQA, full attention, and causal attention are supported. Key padding masks are not supported.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, QuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="CUDNN",
        quant_attention_config=QuantAttentionConfig(
            qk_dtype="mxfp8",
            v_dtype="mxfp8",
        ),
    ),
)
```

```yaml
attention_config:
  backend: CUDNN
  quant_attention_config:
    qk_dtype: mxfp8
    v_dtype: mxfp8
```

For per-tensor FP8, set both `qk_dtype` and `v_dtype` to `fp8`.

## MXFP8 and NVFP4 in the `CUTEDSL` and `FlashInfer` backends

**What it does.** MXFP8 and NVFP4 quantize Q/K with fixed blocks of 32 and 16 elements, respectively, following specialized block-scaling schema which divide into both token dimensions and channel dimensions. V uses FP8 on `CUTEDSL` and FlashInfer SM10X, or NVFP4 on FlashInfer SM12X.

**Requirements and behavior.**

- `CUTEDSL` requires a head dimension of 128 and supports `v_scale_granularity` of `per_tensor` (tensor-wide scale) or `per_channel` (per-head, per-channel scale).
- FlashInfer SM100/SM103 requires a head dimension of 128 and supports MXFP8 or NVFP4 Q/K with FP8 V.
- FlashInfer SM120/SM121 supports NVFP4 Q/K/V and requires self-attention, equal Q/K/V shapes and head counts, a head dimension of 64 or 128, and a sequence length divisible by 128.

**Configuration.**

CUTEDSL with MXFP8 Q/K and FP8 V:

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, QuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=QuantAttentionConfig(
            qk_dtype="mxfp8",
            v_dtype="fp8",
            v_scale_granularity="per_channel",
        ),
    ),
)
```

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    qk_dtype: mxfp8
    v_dtype: fp8
    v_scale_granularity: per_channel
```

FlashInfer with NVFP4 Q/K/V:

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, QuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="FLASHINFER",
        quant_attention_config=QuantAttentionConfig(
            qk_dtype="nvfp4",
            v_dtype="nvfp4",
        ),
    ),
)
```

```yaml
attention_config:
  backend: FLASHINFER
  quant_attention_config:
    qk_dtype: nvfp4
    v_dtype: nvfp4
```

## DeCo-Attention in the `CUTEDSL` backend

**What it does.** DeCo-Attention runs BMM1 on block-scaled low-precision Q/K (`nvfp4` or `mxfp8`) and adds an estimate of the first-order quantization error of the scores back inside the same matrix product. Its preparation runs on the GPU before every attention call; it needs no calibration data and no change to the checkpoint.

| Operand | Preparation |
|---------|-------------|
| Q, K | Optionally smoothed (`qk_smoothing: true`: K channel mean subtracted, followed by per-channel RMS Q/K equalization clamped to `[1/32, 32]`), rotated with a fixed sign-randomized Hadamard matrix, and quantized to `nvfp4` (16-element UE4M3 blocks) or `mxfp8` (32-element UE8M0 blocks). Two compensation terms follow the 128 rotated channels: the Q-residual term on `q_channels` directions and the K-residual term on `k_channels` directions, estimated from sampled Q and K rows. BMM1 runs over 192 or 256 channels for `nvfp4`, and over 128, 160 (SM100/SM103) or 192 channels for `mxfp8`. |
| V | Smoothed: the means of V over blocks of keys are subtracted before quantization and added back weighted by the attention weights. `v_dtype: fp8` stores E4M3 with 128-key blocks, `v_dtype: nvfp4` stores NVFP4 with 16-key blocks; BMM2 runs in the format of V. |

**Requirements and behavior.**

- **GPUs.** SM100, SM103, SM107 and SM120; `qk_dtype: mxfp8` on SM100, SM103 and SM107 only; `v_dtype: nvfp4` on SM120 only. `basis: separate` and `qk_smoothing: true` are supported on all four architectures. Other GPUs and backends reject the recipe when the model is built.
- **Calls on the kernels.** Full self-attention and cross-attention take BF16 inputs, head dimension 128 and a Q head count divisible by the K/V head count. Query length `SQ` and key length `SK` can differ without padding to a common length. Unsupported calls, including causal masks, run unquantized on `VANILLA`. The recipe has been validated on Wan2.2, HunyuanVideo 1.5 and MiniMax-H3. The backend logs the first call that it runs on `VANILLA` and why, once per reason. With `v_dtype: fp8` and no `key_padding_mask`, the 128 highest-score keys of each K/V head move to the last full key tile.
- **Length policy.** Self-attention uses DeCo from 8192 tokens. Cross-attention uses DeCo when both `SQ` and `SK` reach 2048. This applies to explicit cross-attention layers even at equal lengths, and to calls with unequal lengths. Shorter calls use `VANILLA`. These thresholds use physical lengths including padding. Preparation can outweigh the speedup for small inputs.
- **Cosmos3.** Selecting `CUTEDSL` with `algorithm: deco_attention` enables DeCo for bidirectional generation with `v_dtype: fp8`. Cosmos3 rejects `v_dtype: nvfp4`: its first text token is an attention sink with V near zero, and the NVFP4 V coding error of that key dominates the output. The model prepends each sample's valid text keys and values to the generated sequence. Check output quality against BF16 before deployment. The existing CuTe DSL restrictions on Ulysses and Attention2D still apply.
- **Torch compile.** Leave `enable_fullgraph` at its default of `false` to allow the graph break at the DeCo kernel launch.
- **Packed self-attention.** Pass `key_padding_mask` of shape `[B, S]` with valid tokens first. DeCo uses each sample's token count as its prefix length on both paths. It ignores padded keys and returns zeros for padded queries. MiniMax-H3 rejects holes in a packed sequence.
- **Cross-attention.** A `key_padding_mask` of shape `[B, SK]` marks valid keys only. All queries stay valid. Explicit cross-attention layers use `VANILLA` for masked calls to preserve gaps in the mask. Without a mask, the two sequences can have different lengths on DeCo.
- **Modality tags.** Packed self-attention shares `token_tags` and padding across Q and K. In cross-attention, `token_tags` of shape `[SQ]` labels queries and `kv_token_tags` of shape `[SK]` labels keys. DeCo samples an untagged side uniformly. For visual queries and keys with a text prefix, pass only `kv_token_tags`. Separate key tags also mean that the padding mask applies only to keys, even at equal lengths.
- **Sampling.** Each tagged Gram gives 70% weight to sampled visual rows and 30% to all valid text and audio rows pooled together. Each group contributes its mean outer product. A sole group gets full weight.
- **Fixed options.** The recipe sets its scaling granularity and smooths V itself with fixed parameters, so `DeCoQuantAttentionConfig` has no block size, `smooth_k`, `smooth_v` or VC-Attention fields. It does not compose with sparse attention (see [Interaction With Other Features](#interaction-with-other-features)).
- **CUDA graphs.** VisualGen warms up with an eager call of the same shape and configuration, then captures with `torch.cuda.graph`. The eager call compiles the kernels and prepares the rotation matrix and sampling data. Custom callers should also use a PyTorch-managed graph to keep intermediate tensors alive through replay. On replay, DeCo reads the current masks and modality tags and computes valid token counts and sampled rows on the device.

The [Configuration Surface](#configuration-surface) table lists the fields of `DeCoQuantAttentionConfig`, their defaults and accepted values. Select it in YAML with `algorithm: deco_attention`. It also supports the common [layer and step exclusions](#layer-and-step-exclusions).

The supported GPU, precision, and compensation-channel combinations are:

| GPU | `qk_dtype` | `v_dtype` | `q_channels + k_channels` | Default `q_channels` / `k_channels` |
|---|---|---|---|---|
| SM100, SM103 | `nvfp4` | `fp8` | at most 128 | `32` / `32` |
| SM107 | `nvfp4` | `fp8` | at most 128 | `64` / `64` |
| SM120 | `nvfp4` | `fp8` (default), `nvfp4` | at most 64 | `32` / `32` |
| SM100, SM103 | `mxfp8` | `fp8` | at most 64 | `16` / `16` |
| SM107 | `mxfp8` | `fp8` | at most 64 | `32` / `32` |

Config validation runs before model construction without querying the GPU, so when only one of `q_channels` / `k_channels` is set, the unset term is checked against the widest GPU's default (`64` for `nvfp4`, `32` for `mxfp8`); set both counts explicitly for asymmetric pairs such as `qk_dtype: mxfp8, q_channels: 48, k_channels: 16`.

- **Compensation channels and bases.** Each residual uses a multiple of 16 channels. Set either count to zero to drop that term. `basis: shared` (default) uses one eigendecomposition on the sum of the trace-normalized Q and K Gram matrices. `basis: separate` takes the Q-residual basis from the K Gram matrix and the K-residual basis from the Q Gram matrix, and two active terms take a second eigendecomposition.
- **Q/K smoothing.** `qk_smoothing: true` subtracts the sampled K channel mean (using the same 70%/30% modality weights on tagged sequences) and applies per-channel RMS Q/K equalization clamped to `[1/32, 32]` inside the preparation kernels, including for `(0, 0)` uncompensated ranks, with no attention-kernel overhead.
- **Sampling.** For a padded sequence of length `S`, the default budget is `min(S, max(1024, floor(S / 64)))`. For example, with 65,536 positions, 200 valid text or audio tokens and sufficient visual tokens, each Gram matrix uses 1,024 visual rows and all 200 text or audio rows. Padding is excluded from both groups.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, DeCoQuantAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    attention_config=AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=DeCoQuantAttentionConfig(),
    ),
)
```

The equivalent YAML uses FP8 PV and the compensation channel counts shown above.

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    algorithm: deco_attention
```

### Tuning DeCo-Attention

Start with the minimal YAML above and check that the target layer runs DeCo. Self-attention below 8,192 tokens uses `VANILLA`. Compare each change against the default using the same prompts, seeds, resolution and denoising steps. Measure LPIPS against BF16 and time both preparation and the full self-attention call.

| Goal | What to change under `quant_attention_config` |
|---|---|
| Flexibly trade QK width vs fidelity | Tune `q_channels` and `k_channels` in multiples of 16 within the GPU/`qk_dtype` ceiling (NVFP4: up to 128 total on SM100/SM103/SM107 and 64 on SM120; MXFP8: up to 64 total on SM100/SM103/SM107). Even splits work well: for example, raise NVFP4 from `32/32` to `64/64` on SM100/SM103 for higher fidelity, lower NVFP4 from `64/64` to `32/32` on SM107 for lower latency, or switch to `qk_dtype: mxfp8` (`16/16`, `32/32`, or uncompensated `0/0`) when higher Q/K precision is needed. |
| Mitigate channel outliers or large K offsets | Set `qk_smoothing: true` to fuse K-centering and per-channel RMS Q/K equalization (clamped to `[1/32, 32]`) into preparation. Works for both compensated and `(0, 0)` ranks with no attention-kernel overhead. |
| Handle asymmetric Q/K distributions (e.g., multimodal sequences) | Set `basis: separate` so each residual term projects onto the leading eigenvectors of the other operand's Gram matrix. When K spans a wider or more diverse distribution than Q, also raise `k_sample_rate` (or `q_sample_rate` symmetrically) for denser Gram estimation. |
| Reduce preparation time | Lower `q_sample_rate` and `k_sample_rate` together. With the default `min_sample_rows: 1024`, halving both rates from 1/64 to `0.0078125` (1/128) cuts each sample budget from 2,048 to 1,024 at a padded length of 131,072. At 65,536 both rates give 1,024, so a smaller budget also requires lowering `min_sample_rows`. |
| Prioritize throughput on RTX Blackwell (SM120) | Try `v_dtype: nvfp4`. Compare outputs per second at your production batch size and LPIPS against the `v_dtype: fp8` default. |

## PLP Attention in the `CUTEDSL` backend

**What it does.** PLP attention computes full attention on Q, K and V that it quantizes on the GPU inside every call. It needs no calibration data and no change to the checkpoint. `qk_dtype` selects the Q/K format, and every format has one kernel; it has no default.

| `qk_dtype` | Q and K | V |
|---|---|---|
| `nvfp4` | Rotated with a Hadamard transform and stored as two NVFP4 blocks per row. The second block corrects the rounding error of the first, and BMM1 is one NVFP4 product of twice the width. | FP8 |
| `fp6` | Rotated over all 128 channels and stored as 6-bit floating point (E2M3). The preparation costs more than for `fp8` and a score costs less, so this is the faster of the two on long sequences. | FP8 |
| `fp8` | Rotated in groups of 16 channels and stored as FP8 (E4M3). The preparation is the cheapest of the three, so this is the faster of the two on short sequences. | FP8 |

**Requirements and behavior.**

- **GPUs.** B200/GB200 (SM100) and B300/GB300 (SM103). The first attention call on another GPU raises an error.
- **Calls on the kernels.** Full attention without a mask or padding, head dimension 128, a number of query heads that is a multiple of the K/V heads, and contiguous BF16 Q, K and V. The queries and the keys may differ in number, so the kernels serve self-attention and cross-attention.
- **Calls on other backends.** A call the kernels do not take runs unquantized, and the backend logs it once. A call with a causal mask, and every call of a layer with another head dimension, runs on the dense `CUTEDSL` kernels, the same kernels a layer excluded with `ignore` runs on (see [Layer and step exclusions](#layer-and-step-exclusions)). A call with a key padding mask runs on `VANILLA`, which honors the mask.
- **Errors.** A valid sequence length and a K/V cache raise an error, and so do Q, K or V of a full attention call that are not contiguous BF16: the backend neither copies nor casts an operand. With `qk_dtype: nvfp4`, a batch of more than one entry needs the number of queries times the number of query heads to be a multiple of 4; another batch raises `NotImplementedError`.
- **Unsupported combinations.** Sequence parallelism (Ulysses, Attention2D, Ring) and `sparse_attention_config` (see [Interaction With Other Features](#interaction-with-other-features)). The model fails at load.
- **Cosmos3.** The attention of the generation tower meets these requirements. The understanding tower runs causal attention over the text tokens, which runs on the dense `CUTEDSL` kernels.

The [Configuration Surface](#configuration-surface) lists the fields `PlpQuantAttentionConfig` takes. Select it in YAML with `algorithm: plp_attention`.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, PlpQuantAttentionConfig

args = VisualGenArgs(
    model="nvidia/Cosmos3-Nano",
    attention_config=AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=PlpQuantAttentionConfig(
            qk_dtype="nvfp4",
        ),
    ),
)
```

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    algorithm: plp_attention
    qk_dtype: nvfp4
```

For the FP6 or the FP8 kernel, set `qk_dtype` to `fp6` or `fp8`.

## Layer and step exclusions

Use `ignore` for layer exclusions or `ignore_steps` for step exclusions under
`attention_config.quant_attention_config` to exclude attention kernels from quantization.
Excluded attention uses the selected backend's native BF16/FP16 path.
Nonempty layer and step exclusion lists are mutually exclusive across Linear and
attention configurations. For Linear settings, see
[Linear exclusions](../models/visual-generation.md#layer-and-step-exclusions).

**By layer.** `ignore` accepts module paths, `*` wildcard patterns, or
`re:`-prefixed regular expressions.

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    qk_dtype: nvfp4
    v_dtype: fp8
    ignore:
      - "transformer_blocks.1.attn"
      - "transformer_blocks.3.attn"
      - "transformer_blocks.4.attn"
```

**By step.** In this example, attention uses the backend's native BF16/FP16 path
at steps 0 and 2 and remains quantized at the other steps. Step 0 is the first
denoising step.
In two-stage generation, numbering continues across stages: with 8 steps in
Stage 1, `ignore_steps: [9]` selects Stage 2's second step. Each new generation
starts at 0; indices outside the actual total step count raise an error.

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    qk_dtype: nvfp4
    v_dtype: fp8
    ignore_steps: [0, 2]
```

- Step exclusions cannot be combined with diffusion caching.
- Attention exclusions preserve sparse-attention settings: an excluded step
  may still use BF16 sparse attention rather than dense attention.

## Interaction With Other Features

- **Linear-layer quantization** (`VisualGenArgs.quant_config`, e.g. FP8 block scales or NVFP4) is independent and can be combined with any attention recipe.
- **Sparse attention.** On `CUTEDSL`, quantized attention and Video Sparse Attention (VSA) are mutually exclusive and rejected by the validator. On `TRTLLM`, Skip Softmax uses the same backend and the SageAttention unit tests exercise the two together. VC-Attention (`algorithm: vc_attention`), DeCo-Attention (`algorithm: deco_attention`) and PLP attention (`algorithm: plp_attention`) are rejected together with any `sparse_attention_config`.
- **Parallelism.** SageAttention is covered by a multi-GPU Ulysses test (`tests/unittest/_torch/visual_gen/multi_gpu/test_ulysses_sage_attention.py`). The CuTe DSL dense backend produces LSE, so it also composes with Attention2D / Ring context parallelism; the TRTLLM Sage path does not expose LSE through this wrapper. DeCo-Attention does not produce LSE either: it composes with Ulysses, not with Attention2D / Ring. PLP attention attends a whole sequence on one rank: a layer that sequence parallelism shards fails when the model is built.

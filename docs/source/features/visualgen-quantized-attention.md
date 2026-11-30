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
- [Interaction With Other Features](#interaction-with-other-features)

## Overview

Visual generation models spend a large fraction of each denoising step inside attention, and every step is a full-context pass rather than an autoregressive decode. Quantized attention lowers the precision of the tensors the attention kernel itself consumes (Q, K, V), so that BMM1 (`Q·Kᵀ`) and/or BMM2 (`P·V`) run on narrower Tensor Core instructions. This is orthogonal to `VisualGenArgs.quant_config`, which quantizes the linear layers' *weights*: quantized attention quantizes *activations* inside the attention op and leaves the checkpoint untouched, so it needs no calibrated checkpoint and can be switched on for any supported model.

Quantized attention is configured through `VisualGenArgs.attention_config.quant_attention_config`.

### Recipes

A recipe names its algorithm and the Q/K and V formats; the fields column lists the other fields the recipe takes and their accepted values. Only the combinations below are accepted; `AttentionConfig` validates the recipe against the selected backend at construction time and raises `ValueError` otherwise (`tensorrt_llm/visual_gen/args.py`, `_validate_quant_attention_config`). An algorithm with options of its own is selected by `algorithm` and has a config of its own, described in its section below.

| Backend | `qk_dtype` | `v_dtype` | Fields | Common name |
|---|---|---|---|---|
| `TRTLLM` | `int8` | `fp8` | `(q_block_size, k_block_size)`: `(2, 16)` | SageAttention (INT8 QK) for Hopper (`algorithm: sage_attention`) |
| `TRTLLM` | `int8` | `fp8` | `(q_block_size, k_block_size)`: `(1, 1)`, `(1, 4)`, `(1, 16)` | SageAttention (INT8 QK) for B200/GB200 (`algorithm: sage_attention`) |
| `TRTLLM` | `fp8` | `fp8` | `(q_block_size, k_block_size)`: `(1, 1)`, `(1, 4)`, `(1, 16)` | SageAttention (FP8 QK) for Blackwell (`algorithm: sage_attention`) |
| `TRTLLM` | `bf16` | `fp8` | — | PrimTS QK16PV8 for Blackwell (`TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `fp8` | `fp8` | — | PrimTS FP8 for Blackwell (`TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `bf16` | `fp8` | `repair_budget`: `[0, 1)` | VC-Attention-QK16 for Blackwell, V as E4M3 tile residuals with per-channel scales (`algorithm: vc_attention`, `TLLM_FMHA_LIBS=+prims_ts`) |
| `TRTLLM` | `fp8` | `fp8` | `repair_budget`: `[0, 1)` | VC-Attention-QK8 for Blackwell, Hadamard-rotated E4M3 Q/K scaled per 128 tokens and the same V treatment (`algorithm: vc_attention`, `TLLM_FMHA_LIBS=+prims_ts`) |
| `CUDNN` | `fp8` | `fp8` | — | cuDNN FP8 |
| `CUDNN` | `mxfp8` | `mxfp8` | — | cuDNN MXFP8 |
| `CUTEDSL` | `bf16` | `fp8` | — | QK16PV8 |
| `CUTEDSL` | `mxfp8` | `fp8` | `v_scale`: `per_tensor`, `per_channel` | MXFP8 Q/K |
| `CUTEDSL` | `nvfp4` | `fp8` | `v_scale`: `per_tensor`, `per_channel` | NVFP4 Q/K |
| `CUTEDSL` | `nvfp4` | `fp8` | `qk_comp_rank`: `32`, `64` (SM107 only) | DeCo-Attention with FP8 PV, NVFP4 Q/K with compensation channels (`algorithm: deco_attention`) |
| `CUTEDSL` | `nvfp4` | `nvfp4` | `qk_comp_rank`: `32` | DeCo-Attention with NVFP4 PV for SM120 (`algorithm: deco_attention`) |
| `FLASHINFER` | `mxfp8` | `fp8` | — | MXFP8 Q/K |
| `FLASHINFER` | `nvfp4` | `fp8` | — | NVFP4 Q/K |
| `FLASHINFER` | `nvfp4` | `nvfp4` | — | NVFP4 Attention |

A dash marks a recipe that takes nothing beyond `algorithm`, `qk_dtype` and `v_dtype`. On the `TRTLLM` backend, SageAttention (`algorithm: sage_attention`) quantizes per block, and the per-tensor recipes run on the PrimTS FMHA library, which `TLLM_FMHA_LIBS=+prims_ts` enables. VC-Attention (`algorithm: vc_attention`) fixes its scaling granularities as part of the recipe, see [VC-Attention in the `TRTLLM` backend](#vc-attention-in-the-trtllm-backend).

### Choosing and Tuning a Recipe

Choose a quantized-attention recipe by output quality first. Establish an unquantized quality baseline, then evaluate each compatible recipe with representative prompts, input media, resolutions, and fixed seeds. Quantization sensitivity varies by model, so do not assume that a recipe validated for one model will preserve quality for another.

Video quality is generally more sensitive to BMM1 accuracy than BMM2 accuracy, so preserving Q/K precision is the most conservative starting point:

- QK16PV8 keeps Q/K in BF16 and only quantizes V, making it the most conservative quantized-attention recipe.
- On B200/GB200, SageAttention with INT8 Q/K typically matches QK16PV8 quality while delivering higher end-to-end throughput.
- On B300/GB300, start with MXFP8 when optimizing the quality-throughput balance. SageAttention with FP8 Q/K remains an alternative when the `TRTLLM` backend is preferred for the surrounding workload.
- For SageAttention (`algorithm: sage_attention`) with INT8 Q/K, the default `(2, 16)` or `(1, 16)` block-size recipes works well for most cases. Use `(1, 4)` when video quality is not satisfactory.
- The `CUDNN` backend requires Q/K and V to use the same format. Use `fp8` for per-tensor scaling or `mxfp8` for block scaling.
- For VC-Attention (`algorithm: vc_attention`), `repair_budget: 0.005` (0.5% of the tokens as repair rows) runs faster than the default tile means at unchanged quality; `0.005` to `0.02` is the useful range.
- For `CUTEDSL` MXFP8 or NVFP4 recipes, `v_scale: per_channel` uses a separate V scale per head and channel, while `v_scale: per_tensor` uses one tensor-wide V scale. Try the per-channel variant when the tensor-wide scale loses quality.
- For DeCo-Attention (`algorithm: deco_attention`), `v_dtype: fp8` keeps V at 8 bits; where `v_dtype: nvfp4` is available, it also runs BMM2 at 4 bits.

After a recipe meets the quality target, benchmark its end-to-end throughput with the production workload.

### Configuration Surface

| Field | Type | Default | Meaning |
|---|---|---|---|
| `qk_dtype` | `"bf16" \| "fp8" \| "mxfp8" \| "nvfp4"` | `"bf16"` | Q/K element format for BMM1. `bf16` leaves Q/K unquantized. `SageAttentionConfig`: `"int8" \| "fp8"`, default `"int8"`; `VCAttentionConfig`: `"bf16" \| "fp8"`; `DeCoAttentionConfig`: `"nvfp4"`. |
| `v_dtype` | `"fp8" \| "mxfp8" \| "nvfp4"` | `"fp8"` | V element or block-scaled format for BMM2. `SageAttentionConfig` and `VCAttentionConfig`: `"fp8"`; `DeCoAttentionConfig`: `"fp8" \| "nvfp4"`. |
| `algorithm` | `"default" \| "sage_attention" \| "vc_attention" \| "deco_attention"` | `"default"` | Selects the config class. `default`, or unset, is a `QuantAttentionConfig`, a recipe given by `qk_dtype`, `v_dtype` and `v_scale`; the other values select the config of an algorithm with fields of its own, described in its section below. |
| `v_scale` | `"per_tensor" \| "per_channel"` | `"per_tensor"` | Granularity of the V scale: one tensor-wide V scale, or one scale per head and channel. Only the `CUTEDSL` MXFP8 and NVFP4 recipes take `per_channel`; the other recipes fix their V scale, see the recipe table. `QuantAttentionConfig` only. |
| `q_block_size` | int ≥ 1 | `1` | Q tokens per SageAttention quantization block. `SageAttentionConfig` only. |
| `k_block_size` | int ≥ 1 | `16` | K tokens per SageAttention quantization block. `SageAttentionConfig` only. |
| `smooth_k` | bool | `False` | SageAttention only. Subtract the per-channel K mean before quantizing K. |
| `smooth_v` | bool | `False` | SageAttention only. Subtract the per-channel V mean before quantizing V and add it back to the output. Applied where attention runs on the PrimTS kernels; see [SageAttention in the `TRTLLM` backend](#sageattention-in-the-trtllm-backend). |
| `repair_budget` | float in `[0, 1)` | `0.0` | Fraction of tokens VC-Attention appends as V repair rows instead of restoring tile means. `0` restores the means. `VCAttentionConfig` only. |
| `qk_comp_rank` | `32 \| 64` | `32` | Rank of the compensation per head, the number of directions along which the quantization error of the scores of Q and of K is compensated. `64` is an option on SM107 only. `DeCoAttentionConfig` only; see [DeCo-Attention in the `CUTEDSL` backend](#deco-attention-in-the-cutedsl-backend). |

A configuration written for an earlier release maps onto these fields as follows: a recipe with nonzero `q_block_size`/`k_block_size` adds `algorithm: sage_attention`; `v_block_size: 1` becomes `v_scale: per_channel` and `v_block_size: 0` is dropped; `vc_attention: true` becomes `algorithm: vc_attention` and `vc_repair_budget` becomes `repair_budget`; `deco_attention: true` becomes `algorithm: deco_attention`.

Routing (`tensorrt_llm/_torch/visual_gen/attention/backends/utils.py`) forwards the validated `quant_attention_config` into the backend constructor: `TrtllmAttention` for `TRTLLM`, `CuDNNAttention` for `CUDNN`, `FlashInferAttention` for `FLASHINFER`, and for `CUTEDSL` the dense `CuTeDSLAttention` FMHA backend, or `DeCoAttention` for a `DeCoAttentionConfig`.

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
- `smooth_v` needs a kernel that adds the V mean back to the output. The PrimTS kernels behind VSA and SOL do; with `smooth_v`, dense attention calls (dense layers and timesteps, or a dense model) also run on PrimTS where their shape allows. The trtllm-gen kernels quantize V without the mean and log a warning once. PrimTS runs on B200/GB200 and B300/GB300 only, so H100/H200/H800/H20 reject `smooth_v`.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, SageAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="TRTLLM",
        quant_attention_config=SageAttentionConfig(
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
from tensorrt_llm.visual_gen import AttentionConfig, VCAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    attention_config=AttentionConfig(
        backend="TRTLLM",
        quant_attention_config=VCAttentionConfig(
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

- Quantized cuDNN attention requires an SM100 or SM103 Blackwell GPU.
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

- `CUTEDSL` requires a head dimension of 128 and supports `v_scale` of `per_tensor` (tensor-wide scale) or `per_channel` (per-head, per-channel scale).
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
            v_scale="per_channel",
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
    v_scale: per_channel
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

**What it does.** DeCo-Attention runs BMM1 on 4-bit Q/K and adds an estimate of the first-order quantization error of the scores back inside the same matrix product. Its preparation runs on the GPU before every attention call; it needs no calibration data and no change to the checkpoint.

| Operand | Preparation |
|---------|-------------|
| Q, K | Rotated with a fixed sign-randomized Hadamard matrix and quantized to NVFP4. The `qk_comp_rank` directions per head (32 by default) that hold most of the energy of Q and K, estimated on a sample of the tokens, give 2 × `qk_comp_rank` compensation channels next to the 128 rotated ones, so BMM1 is one NVFP4 product over 192 channels at rank 32. |
| V | Smoothed: the means of V over blocks of keys are subtracted before quantization and added back weighted by the attention weights. `v_dtype: fp8` stores E4M3 with 128-key blocks, `v_dtype: nvfp4` stores NVFP4 with 16-key blocks; BMM2 runs in the format of V. |

**Requirements and behavior.**

- **GPUs.** SM100, SM103, SM107 and SM120; `v_dtype: nvfp4` on SM120 only, the option `qk_comp_rank: 64` on SM107 only. Other GPUs and backends reject the recipe when the model is built.
- **Calls on the kernels.** Self-attention with head dimension 128, as many K/V heads as Q heads, BF16 inputs and at least 8192 rows. The backend runs every other call unquantized on `VANILLA`: cross-attention, a causal mask, another dtype, a shorter sequence such as the text of a token refiner, and every call of a layer with another head dimension or K/V head count. A model whose sequence has a fixed length and one modality needs no code for the recipe. A model whose sequence carries padding or packs several modalities passes the key padding mask and the token tags of the next two items, as MiniMax-H3 and HunyuanVideo 1.5 do. The recipe is validated on Wan2.2, HunyuanVideo 1.5 and MiniMax-H3; a model whose self-attention has fewer than 8192 tokens, such as FLUX or Qwen-Image at common image sizes, runs it on `VANILLA`. The backend logs the first call that it runs on `VANILLA` and why, once per reason.
- **Padding.** A self-attention call marks its tokens with `key_padding_mask` (`[B, S]`, true for a token). Padded rows get no attention weight, whatever they hold, and return zeros. The tokens of every sample come first and its padding after them (`requires_trailing_padding`): the backend reads the mask as the count of tokens of every sample, on the kernels and on `VANILLA` alike, so a mask with padding between tokens is attended as if those tokens came first. Samples of a batch may hold different numbers of tokens. MiniMax-H3 rejects a packed sequence with padding between its tokens under this recipe.
- **Joint sequences.** A model whose sequence packs text or audio tokens with the video tokens passes the modality of every position (`token_tags`). Half of the sampled tokens then come from the text and audio tokens, for every sample from its own tokens; without tags the sample is uniform.
- **Fixed options.** The recipe sets every scaling granularity and smooths V itself with fixed parameters, so `DeCoAttentionConfig` has no scaling or smoothing fields. The compensation rank is `qk_comp_rank`, 32 by default. A larger rank widens BMM1 and lowers the score error. It does not compose with sparse attention (see [Interaction With Other Features](#interaction-with-other-features)).
- **CUDA graphs.** The kernels are JIT-compiled on first use and keep no state between calls. A capture follows an eager forward of the same shape, which the CUDA graph runner's warm-up provides; a kernel variant or the inputs of a shape first met under capture raise an error. Every kernel compilation is logged with its key and its time. The token counts and the sampled tokens of a call are computed on the device, so a captured call follows the content of its mask and tags tensors on replay.

**Configuration.**

```python
from tensorrt_llm import VisualGenArgs
from tensorrt_llm.visual_gen import AttentionConfig, DeCoAttentionConfig

args = VisualGenArgs(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    attention_config=AttentionConfig(
        backend="CUTEDSL",
        quant_attention_config=DeCoAttentionConfig(
            qk_dtype="nvfp4",
            v_dtype="fp8",
        ),
    ),
)
```

```yaml
attention_config:
  backend: CUTEDSL
  quant_attention_config:
    algorithm: deco_attention
    qk_dtype: nvfp4
    v_dtype: fp8
```

For NVFP4 PV, set `v_dtype` to `nvfp4`.

## Interaction With Other Features

- **Linear-layer quantization** (`VisualGenArgs.quant_config`, e.g. FP8 block scales or NVFP4) is independent and can be combined with any attention recipe.
- **Sparse attention.** On `CUTEDSL`, quantized attention and Video Sparse Attention (VSA) are mutually exclusive and rejected by the validator. On `TRTLLM`, Skip Softmax uses the same backend and the SageAttention unit tests exercise the two together. VC-Attention (`algorithm: vc_attention`) and DeCo-Attention (`algorithm: deco_attention`) are rejected together with any `sparse_attention_config`.
- **Parallelism.** SageAttention is covered by a multi-GPU Ulysses test (`tests/unittest/_torch/visual_gen/multi_gpu/test_ulysses_sage_attention.py`). The CuTe DSL dense backend produces LSE, so it also composes with Attention2D / Ring context parallelism; the TRTLLM Sage path does not expose LSE through this wrapper. DeCo-Attention does not produce LSE either: it composes with Ulysses, not with Attention2D / Ring.

# Quantization

## Quantization in TensorRT LLM

Quantization is a technique used to reduce memory footprint and computational cost by converting the model's weights and/or activations from high-precision floating-point numbers (like BF16) to lower-precision data types, such as INT8, FP8, or FP4.

TensorRT LLM offers a variety of quantization recipes to optimize LLM inference. These recipes can be broadly categorized as follows:

* FP4
* FP8 Per Tensor
* FP8 Block Scaling
* FP8 Rowwise
* FP8 KV Cache
* NVFP4 KV Cache
* W4A16 GPTQ
* W4A8 GPTQ
* W4A16 AWQ
* W4A8 AWQ


## Usage

For quantized Kimi KDA recurrent state, see [KDA 2FP4 checkpoint replay](kda-2fp4-replay.md).

The default PyTorch backend supports FP4 and FP8 quantization on the latest Blackwell and Hopper GPUs.

### Running Pre-quantized Models

TensorRT LLM can directly run [pre-quantized models](https://huggingface.co/collections/nvidia/model-optimizer-66aa84f7966b3150262481a4) generated with the [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer).

```python
from tensorrt_llm import LLM
llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')
llm.generate("Hello, my name is")
```

#### FP8 KV Cache

```{note}
TensorRT LLM allows you to enable the FP8 KV cache manually, even for checkpoints that do not have it enabled by default.

For encoder-decoder models in the PyTorch backend, KV-cache quantization
applies to decoder self-attention only. The cross-attention pool is sized and
allocated in the model dtype because cross-attention does not quantize K/V.
This applies whether FP8 or NVFP4 is selected explicitly or inherited from the
checkpoint with `dtype="auto"`; existing hardware-specific restrictions still
apply to the self-attention cache.
`cross_kv_cache_fraction` divides the memory budget between the two pools.
Their token capacities reflect their respective dtypes and are each limited
by an explicit `max_tokens`, when provided.
```

Here is an example of how to set the FP8 KV Cache option:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig
llm = LLM(model='/path/to/model',
          kv_cache_config=KvCacheConfig(dtype='fp8'))
llm.generate("Hello, my name is")
```

#### NVFP4 KV Cache

To enable NVFP4 KV cache, offline quantization with ModelOpt is required. Please follow the below section for instructions.
After the quantization is done, the NVFP4 KV cache option can be set by:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig
llm = LLM(model='/path/to/model',
          kv_cache_config=KvCacheConfig(dtype='nvfp4'))
llm.generate("Hello, my name is")
```

This configures an active NVFP4 KV cache on the GPU. To keep the active GPU KV
cache in its normal runtime type and use NVFP4 only while Pages reside in Host
or Disk storage, see [KV Cache Compression](kv-cache-compression.md).

#### NVFP4 KV Cache Layout of DSA Models

Models with DeepSeek sparse attention (DSA) and a 512 + 64 MLA latent
(DeepSeek-V3.2, GLM-5) can store each token of an NVFP4 KV cache as one 352-byte
record per layer: the 512 compressed values as E2M1 with one E4M3 scale per 16
values, and the 64 rotary values as E4M3. On SM100, SM103 and SM107 the
generation attention reads these records in place; the context phase expands
the selected tokens to FP8 rows first.

`TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT` selects the layout. `auto` (default) stores
records where the generation attention reads them in place, and uses the
`residual` layout everywhere else: with a mixed-precision KV cache
(`kv_cache_config.dtype="mixed_*"`), with sparse KV cache offload, with KV cache
manager V1, on other GPUs, without `nvidia-cutlass-dsl>=4.7` (on SM107, a version
with the Rubin helpers), with Helix parallelism, and when `TLLM_FMHA_LIBS`
removes `prims_ts_dsa_sparse_mla`. `residual` stores all 576 values as E2M1
under one global scale, with a second E2M1 code for the rotary values; its
generation attention expands the selected tokens to FP8 rows. `fp8rope` requests
records, which are expanded to FP8 rows where they cannot be read in place, and
fails with a cache that does not support them.
Servers that exchange KV caches, such as the context and generation servers of a
disaggregated deployment, must use the same layout. `auto` follows each server's
cache configuration (including sparse KV cache offload, mixed-precision KV
caches and the cache-manager version), GPU, installed CuTe DSL, Helix parallelism,
and `TLLM_FMHA_LIBS`. If those automatic choices differ, explicitly select a
layout supported by every exchanging server. For disaggregated NVFP4 DSA serving
with generation-side sparse KV cache offload, setting
`TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT=residual` on all context and generation servers
resolves the `auto` layout mismatch, even on otherwise identical nodes.
Exchanging servers must also use matching
`TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION` settings (for example, leave the default
`1` on every server), because this setting changes the residual cache's data and
scale byte counts.
Offloaded caches do not support `fp8rope`, so a resident worker that selects
`fp8rope` under `auto` would otherwise use a different representation. If `auto`
already selects `residual` on every worker, no explicit override is needed.

#### MLA Latent Scale for Quantized KV Caches

MLA models (DeepSeek-V3 family, GLM) store one latent per token in the KV cache.
Its magnitude is set by `kv_a_layernorm.weight`, which some checkpoints train far
below one in a few layers: GLM-5.3 has an RMS of 0.003 to 0.01 in its first eight
layers. Such values fall under the smallest normal E4M3 number (2^-6), so an FP8
latent, and the block scales of an NVFP4 latent, keep almost no precision there.

For models with DeepSeek sparse attention (DSA) and an NVFP4 KV cache, the PyTorch
backend therefore multiplies `kv_a_layernorm.weight` of each layer by a power of
two that brings the latent to an RMS of about one, and divides `kv_b_proj` by the
same factor while loading the weights. The model output is unchanged; only the
values the cache stores move into the range the quantized formats resolve. This
needs a floating-point `kv_b_proj`: a checkpoint whose FP8 `kv_b_proj` is
dequantized while loading (the DeepSeek FP8 checkpoints) is scaled, and layers
whose `kv_b_proj` stays quantized in the model are left as they are. Dense MLA is not
scaled by default: it multiplies the NVFP4 latent as block-scaled operands, which
a power-of-two scale leaves unchanged.

`TRTLLM_MLA_LATENT_SCALE` controls this: `auto` (default) brings the latent of an
NVFP4 KV cache of a DSA model to an RMS of 1.0, a positive number brings the
latent of any quantized KV cache (FP8 and dense MLA included) to that RMS, and
`off` loads the weights unchanged.
The setting changes the values stored in the KV cache, so servers that exchange
KV caches, such as the context and generation servers of a disaggregated
deployment, must use the same one.

#### MLA RoPE Mixing for Quantized KV Caches

The RoPE part of an MLA key has 64 coordinates, and a few of them, the
low-frequency pairs, carry most of each attention score. When the KV cache
stores this part in FP8 (an FP8 KV cache, or the `fp8rope` records of an NVFP4
KV cache), the rounding errors of these few coordinates add up instead of
averaging out.

`TRTLLM_MLA_ROPE_HADAMARD=1` makes the MLA RoPE kernels of the TRTLLM attention
backend multiply the rotated RoPE part of every query head and of every key by
one orthogonal matrix, an 8 × 8 Hadamard matrix scaled by 1/√8 over the
coordinates {j, j + 8, …, j + 56}, before it is stored or quantized. In exact
arithmetic the attention scores do not change, while the rounding error is
spread over the head. A mixed value can reach √8 times the largest value of its
group of eight, and the formats have fixed ranges: E4M3 clips above 448 (FP8 KV
caches, FP8 queries and `fp8rope` records), and the `residual` layout loses
precision or clips above `TRTLLM_NVFP4_MLA_KV_CACHE_AMAX` (100 by default). On
GLM-5.3, the RoPE pair norms of the keys and queries of 8 agentic trajectories
bound the mixed values at any position by 15 for K and 61 for Q (13 and 65
without the mixing), well inside both ranges; other models have not been
measured. The size and the format of the KV cache do not change. On
GLM-5.3-NVFP4 with an NVFP4 `fp8rope` KV cache it cut the attention-output error
from 13.6% to 10.2% (FP8 KV cache: 11.5% to 7.4%), for about 1.4 ns per token
and layer in the context append kernel, about 0.1% of a prefill. The switch is
experimental and off by default; a process reads it once, when the first MLA
RoPE kernel or check needs it.

It applies to MLA layers with a 512 + 64 latent (DeepSeek-V3 family, GLM-5) of
the built-in model implementations on the TRTLLM attention backend, with BF16 or
FP16 activations and a KV cache in the model's dtype or in FP8, or an NVFP4 KV
cache with DSA sparse attention (`fp8rope` records or the `residual` layout).
Layers without a RoPE part have nothing to mix and are left alone.

Each Modeling V2 ModelCore decides for itself whether it follows the setting,
and has to keep one RoPE basis across the prefill, decode and fallback kernels
that share its KV cache. While the setting is on, the GLM-5.2/5.3-NVFP4 route
declines the ModelCores that also apply the MLA RoPE with kernels of their own
(the sm103 TP8 and TEP4 and the sm107 low-latency ones): `modeling_v2: auto`
builds the built-in implementation instead, which can be slower, and `require`
fails. The sm107 high-throughput ModelCore applies the MLA RoPE only with the
kernels above and follows the setting. The routes of other models do not check
the setting; with it, set `modeling_v2: "off"` to run their built-in
implementation, which can be slower where a ModelCore is the default (such as
Kimi K3) and which Kimi K3.1 does not have.

In the built-in implementations, every other path that applies the RoPE of the
target model's MLA layers fails with an error instead of running without the
mixing: when the layer is built, the other attention backends (such as
`VANILLA` and `FLASHINFER`), the `fp8_ds_mla` KV cache, the DeepSeek-V4 latent
and dense FP4 MLA (an NVFP4 KV cache without sparse attention); when the model
loads, a mixed-precision KV cache with DSA or DeepSeek-V4 sparse attention; and
at their first call, the fused kv-norm and in-place MLA RoPE kernels and FP32
activations. A draft model that applies the RoPE of its own queries and keys
and keeps a KV cache of its own, such as the standalone MLA DSpark drafter of
Kimi K3, is not affected: its cache stays unmixed.

The setting changes the values stored in the KV cache, so servers that exchange
KV caches, such as the context and generation servers of a disaggregated
deployment, must use the same one; nothing checks this across servers. When
changing this setting, use a fresh namespace for externally cached prefixes: a
Mooncake pool, for example, can retain keys written before a restart, even when
all live workers now use the same setting. For a Mooncake store, that is
`kv_connector_config.mooncake_store.namespace`, or the `namespace` of the client
configuration that an inherited `MOONCAKE_CONFIG_PATH` names, which takes
precedence over it.

#### NVFP4_PLUS MoE from MXFP4 Checkpoints

On Rubin (SM107), the routed experts of an MXFP4 checkpoint can run as NVFP4_PLUS:
E2M1 values with one UE5M3 scale per 32 values and no FP32 global scale. The E2M1
weights load unchanged, every E8M0 scale becomes the UE5M3 scale of the same power
of two, and the expert activations are quantized to the same format, so both MoE
GEMMs run in FP4 without requantizing the checkpoint.

Set `OVERRIDE_QUANT_ALGO=NVFP4_PLUS` and use the CuteDSL MoE backend. Under this
override, `moe_config.backend: AUTO` selects `CUTEDSL`, and any other backend is
rejected.

```bash
OVERRIDE_QUANT_ALGO=NVFP4_PLUS trtllm-serve <MXFP4 checkpoint> --config config.yaml
```

```yaml
moe_config:
  backend: CUTEDSL
```

NVFP4_PLUS supports bias-free SwiGLU experts, such as the routed experts of
DeepSeek-V4. It needs `hidden_size` to be a multiple of 512 and the per-rank MoE
intermediate size to be a multiple of 128.


#### Four Over Six Activations for NVFP4 Linear Layers

Four Over Six is an optional activation quantization for NVFP4 W4A4 linear layers.
For each block of 16 values, the quantizer maps the block maximum to 6 and to 4.
It keeps the block scale with the smaller error. The output is standard NVFP4 data,
so the weights and the GEMMs do not change.

To enable Four Over Six, add an `activation_4over6` entry to the `quantization`
block of `hf_quant_config.json`. An empty entry uses the defaults.

```json
{
  "quantization": {
    "quant_algo": "NVFP4",
    "activation_4over6": {"err_mode": "MSE"}
  }
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `err_mode` | `"MSE"` | Error that selects the block scale: `"MSE"` or `"MAE"`. |
| `e4m3_max` | `256` | E4M3 maximum of the activation global scale, `e4m3_max * 6 / amax`. |
| `input_scale_e4m3_max` | `448` | E4M3 maximum that the checkpoint `input_scale` uses. |
| `search` | `true` | Set `false` to use the standard encoding on the same path. |

Set `err_mode` and `e4m3_max` to the values the checkpoint was calibrated or
trained with. If either one is missing, TensorRT LLM uses the default and logs a
warning.

The scale for 4 is 1.5 times the scale for 6. The default `e4m3_max` of 256
keeps both scales below the E4M3 maximum of 448. ModelOpt writes
`input_scale = amax / (6 * 448)`, and TensorRT LLM converts this value when it
loads the layer. If a checkpoint already stores `amax / (6 * 256)`, set
`input_scale_e4m3_max` to 256.

Four Over Six applies to NVFP4 checkpoints and to the NVFP4 layers of
`MIXED_PRECISION` checkpoints. A layer entry in `quantized_layers` overrides the
checkpoint entry, and `"activation_4over6": null` keeps that layer on the
standard encoding. Layers that load into one fused projection (Q, K and V;
gate and up) must have the same setting, and each of them must have an entry
when one of them enables Four Over Six. The feature needs Blackwell GPUs and
FP16 or BF16 activations.

Only the built-in PyTorch model implementation supports Four Over Six. Loading
fails with an error when the checkpoint enables it for VisualGen or for the
fused MLA projection (`q_a_proj` and `kv_a_proj_with_mqa`) of DeepSeek-V3 and V4.
Other layers of these models can use it. Modeling V2 targets do not claim these checkpoints:
with `modeling_v2="auto"` the built-in implementation runs, and with
`"require"` loading fails. Other inference engines do not read this field, so a
checkpoint that enables it runs standard NVFP4 activations there.

This field covers activations only. Weights that ModelOpt quantized with its
own Four Over Six option are standard NVFP4 weights and need no setting.
Fused RMSNorm, SwiGLU and attention output kernels do not quantize the input of
these layers. The layers quantize their own input, and the scale search adds work
to each quantization. In a test with a 27B Qwen3.5 model on GB300 with MTP,
throughput decreased by approximately 6%. Most of this decrease comes from the
scale search, not from the unfused kernels.

To compare accuracy, set `"search": false` and `"e4m3_max": 448`. The result
is identical to standard NVFP4 on the same code path.

### Offline Quantization with ModelOpt

If a pre-quantized model is not available on the [Hugging Face Hub](https://huggingface.co/collections/nvidia/model-optimizer-66aa84f7966b3150262481a4), you can quantize it offline using ModelOpt.

Follow this step-by-step guide to quantize a model:

```bash
git clone https://github.com/NVIDIA/Model-Optimizer.git
cd Model-Optimizer/examples/llm_ptq
scripts/huggingface_example.sh --model <huggingface_model_card> --quant fp8
```

#### NVFP4 KV Cache

To generate the checkpoint for NVFP4 KV cache:

```bash
git clone https://github.com/NVIDIA/Model-Optimizer.git
cd Model-Optimizer/examples/llm_ptq
scripts/huggingface_example.sh --model <huggingface_model_card> --quant fp8 --kv_cache_quant nvfp4
```

The example above uses FP8 weight/activation quantization with an NVFP4 KV cache.
Dense FP4 MLA also has model-specific checkpoint recipes, including NVFP4 MoE
weights; its KV-cache precision is configured separately.

## Model Support Matrix

| Model          |  NVFP4  | MXFP4  | FP8(per tensor)| FP8(block scaling) | FP8(rowwise) | FP8 KV Cache | NVFP4 KV Cache | W4A8 AWQ  | W4A16 AWQ | W4A8 GPTQ  | W4A16 GPTQ |
| :------------- | :---:   | :---:  | :---: | :---: | :---: | :---: |:---:| :-------: | :-------: | :--------: | :--------: |
| BERT           |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| DeepSeek-R1    |   Y     |   .    |   .   |   Y   |   .   |   Y   | Y[^fp4-mla] |     .     |     .     |     .      |     .      |
| EXAONE         |   .     |   .    |   Y   |   .   |   .   |   Y   |  .  |     Y     |     Y     |     .      |     .      |
| Gemma 3        |   .     |   .    |   Y   |   .   |   .   |   Y   |  .  |     Y     |     Y     |     .      |     .      |
| GPT-OSS        |   .     |   Y    |   .   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| LLaMA          |   Y     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     Y     |     .      |     Y      |
| LLaMA-v2       |   Y     |   .    |   Y   |   .   |   .   |   Y   |  Y  |     Y     |     Y     |     .      |     Y      |
| LLaMA 3        |   .     |   .    |   .   |   .   |   Y   |   Y   |  Y  |     Y     |     .     |     .      |     .      |
| LLaMA 4        |   Y     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| Mistral        |   .     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     Y     |     .      |     .      |
| Mixtral        |   Y     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| Phi            |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     Y     |     .     |     .      |     .      |
| Qwen           |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     Y     |     Y     |     .      |     Y      |
| Qwen-2/2.5     |   Y     |   .    |   Y   |   .   |   .   |   Y   |  .  |     Y     |     Y     |     .      |     Y      |
| Qwen-3         |   Y     |   .    |   Y   |   .   |   .   |   Y   |  Y  |     .     |     Y     |     .      |     Y      |
| BLIP2-OPT      |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| BLIP2-T5       |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |
| LLaVA          |   .     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     Y     |     .      |     Y      |
| VILA           |   .     |   .    |   Y   |   .   |   .   |   Y   |  .  |     .     |     Y     |     .      |     Y      |
| Nougat         |   .     |   .    |   .   |   .   |   .   |   Y   |  .  |     .     |     .     |     .      |     .      |


```{note}
The vision component of multi-modal models (BLIP2-OPT/BLIP2-T5/LLaVA/VILA/Nougat) uses FP16 by default.
The language component decides which quantization methods are supported by a given multi-modal model.
```


[^fp4-mla]: Dense DeepSeek-family MLA generation with an NVFP4 KV cache uses
    Triton on SM100/SM103, or Triton/CuTe DSL on SM107. Model loading validates
    the worker and context-parallel configuration. The existing
    `TestDeepSeekV3Lite::test_nvfp4_mla` accuracy case covers the Triton path on B300.

## Hardware Support Matrix

| Model          |  NVFP4  | MXFP4  | FP8(per tensor)| FP8(block scaling) | FP8(rowwise) | FP8 KV Cache | NVFP4 KV Cache | W4A8 AWQ  | W4A16 AWQ | W4A8 GPTQ  | W4A16 GPTQ |
| :------------- | :---:   | :---:  | :---: | :---: | :---: | :---: | :---: | :-------: | :-------: | :--------: | :--------: |
| Blackwell(sm120)       |   Y     |   Y    |   Y   |   .   |   .   |   Y   |   .   |     .     |     .     |     .      |     .      |
| Blackwell(sm100/103)       |   Y     |   Y    |   Y   |   Y   |   .   |   Y   |   Y   |     Y     |     Y     |     Y      |     Y      |
| Rubin(sm107)       |   Y     |   Y    |   Y   |   Y   |   .   |   Y   | Y[^rubin-nvfp4-kv] |     Y     |     Y     |     Y      |     Y      |
| Hopper           |   .     |   .    |   Y   |   Y   |   Y   |   Y   |   .   |     Y     |     Y     |     Y      |     Y      |
| Ada Lovelace          |   .     |   .    |   Y   |   .   |   .   |   Y   |   .   |     Y     |     Y     |     Y      |     Y      |
| Ampere         |   .     |   .    |   .   |   .   |   .   |   Y   |   .   |     .     |     Y     |     .      |     Y      |

[^rubin-nvfp4-kv]: On SM107, NVFP4 KV cache is retained for dense FP4 MLA with
    the TRTLLM attention backend, DSA with a non-mixed KV-cache dtype, MiniMax-M3
    MSA sparse layers, and modeling-v2 targets that explicitly support NVFP4 KV
    cache (such as GLM-5.2). MiniMax-M3 MSA dense and draft layers use FP8.
    Other attention configurations, including standard-attention
    LLaMA-v2, LLaMA 3 and Qwen-3, fall back to FP8 KV cache with a warning at load.
    A `mixed_*` dtype is rejected by this SM107 guard only when its effective
    mapped quantization remains NVFP4 and none of the supported paths applies,
    as with `mixed_nvfp4_*` on DSA. For ordinary dense models,
    `mixed_nvfp4_fp8` maps to FP8 for this check and does not trigger that rejection.

```{note}
FP8 block wise scaling GEMM kernels for sm100/103/107 are using MXFP8 recipe (E4M3 act/weight and UE8M0 act/weight scale), which is slightly different from SM90 FP8 recipe (E4M3 act/weight and FP32 act/weight scale).
```


## Quick Links

- [KV Cache Compression](kv-cache-compression.md)
- [Pre-quantized Models by ModelOpt](https://huggingface.co/collections/nvidia/model-optimizer-66aa84f7966b3150262481a4)
- [ModelOpt Support Matrix](https://nvidia.github.io/Model-Optimizer/guides/0_support_matrix.html)

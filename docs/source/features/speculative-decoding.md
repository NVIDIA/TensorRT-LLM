# Speculative Decoding

Speculative decoding is a technique for accelerating LLM inference at low batch sizes. A lightweight drafting mechanism proposes candidate tokens, and the target model verifies them in a single forward pass. Tokens that match are accepted, reducing the number of sequential forward passes needed.

## Quick Start

The maximum draft length is controlled by `max_draft_len`. EAGLE 3 and single-layer MTP-Eagle (`use_mtp_vanilla=False`) can optionally generate a [dynamic draft tree](#dynamic-tree-mode) with `use_dynamic_tree=True`. For supported linear drafting modes, advanced runtime controls can adjust draft length or disable speculation as the batch size or acceptance rate changes. See [Advanced runtime controls](#advanced-runtime-controls) for supported modes, examples, and current limitations.

### Draft/Target

Draft/target is the simplest form of speculative decoding. In this approach, an arbitrary draft model is used to produce draft tokens. It is important to make sure that the draft and target models were trained with the same tokenizer, else the acceptance rate is extremely low and performance is regressed.

```python
from tensorrt_llm.llmapi import DraftTargetDecodingConfig

# Option 1: Use a HuggingFace Hub model ID (auto-downloaded)
speculative_config = DraftTargetDecodingConfig(
    max_draft_len=3, speculative_model="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B")

# Option 2: Use a local path
# speculative_config = DraftTargetDecodingConfig(
#     max_draft_len=3, speculative_model="/path/to/draft_model")

llm = LLM("/path/to/target_model", speculative_config=speculative_config, disable_overlap_scheduler=True)
```

### EAGLE 3

The EAGLE 3 algorithm is described in the paper [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/pdf/2503.01840).
By default, each request uses a single sequence (linear chain) of draft tokens with length `max_draft_len`. Optionally, dynamic tree draft generation can be enabled to improve acceptance rates — see [Dynamic Tree Mode](#dynamic-tree-mode) below.

The following draft model checkpoints can be used for EAGLE 3:
* Llama 3 variants: [use the checkpoints from the authors of the original EAGLE 3 paper](https://huggingface.co/yuhuili).
* Llama 4 Maverick: [use the checkpoint from the NVIDIA HuggingFace repository](https://huggingface.co/nvidia/Llama-4-Maverick-17B-128E-Eagle3).
* Other models, including `gpt-oss-120b` and `Qwen3`: check out the [Speculative Decoding Modules](https://huggingface.co/collections/nvidia/speculative-decoding-modules) collection from NVIDIA.

```python
from tensorrt_llm.llmapi import Eagle3DecodingConfig

model = "meta-llama/Llama-3.1-8B-Instruct"
speculative_model = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"

speculative_config = Eagle3DecodingConfig(
    max_draft_len=3,
    speculative_model=speculative_model)

llm = LLM(model, speculative_config=speculative_config)
```

EAGLE 3 can be combined with the [Suffix Automaton enhancement](#suffix-automaton-sa-enhancement) for improved acceptance rates on repetitive content. See the SA section below for details.

#### Dynamic Tree Mode

Dynamic tree mode enables tree-structured draft generation for EAGLE 3 and MTP-Eagle, where the drafter expands multiple candidate tokens at each layer instead of a single token. This can improve acceptance rates compared to linear drafting at the cost of additional compute per generation step.

With `MTPDecodingConfig`, dynamic trees require a checkpoint with exactly one MTP layer and `use_mtp_vanilla=False` (MTP-Eagle). Vanilla MTP and multi-layer MTP checkpoints do not support this dynamic-tree path. The MTP-Eagle dynamic-tree path supports greedy decoding only; non-greedy sampling is unsupported.

To enable dynamic tree mode, set `use_dynamic_tree=True` on `Eagle3DecodingConfig` or a supported MTP-Eagle `MTPDecodingConfig` and provide the following parameters:

* `use_dynamic_tree` (`bool`): Enables dynamic tree draft generation.
* `dynamic_tree_max_topK` (`int`): Maximum number of tokens to expand per node at each draft layer.
* `max_total_draft_tokens` (`int`, optional): Total draft token budget for the tree. Must satisfy `max_draft_len <= max_total_draft_tokens <= dynamic_tree_max_topK * max_draft_len`. Defaults to `dynamic_tree_max_topK * max_draft_len` if not set.

When `use_dynamic_tree=True`, the dynamic tree CUDA buffers are pre-allocated based on the `LLM`'s `max_batch_size`, which is propagated internally and must not be passed directly to the speculative decoding configuration.

```python
from tensorrt_llm.llmapi import Eagle3DecodingConfig

speculative_config = Eagle3DecodingConfig(
    max_draft_len=6,
    speculative_model="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    use_dynamic_tree=True,
    dynamic_tree_max_topK=10,
    max_total_draft_tokens=60,
)

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

```{note}
Dynamic tree mode is currently **not supported** for models that use sliding window attention or MLA (Multi-Latent Attention), such as DeepSeek and gpt-oss models.

`max_concurrency` and `draft_len_schedule` support linear drafting only. Do not combine either option with `use_dynamic_tree=True`; the combination can fail during startup or CUDA graph warmup.
```

### NGram

```{warning}
NGram speculative decoding is deprecated and will be removed in January 2027. Use standalone Suffix Automaton speculative decoding (`SADecodingConfig`) instead.
```

The NGram method is an implementation of [this Prompt Lookup Decoding algorithm](https://github.com/apoorvumang/prompt-lookup-decoding).

When the NGram algorithm is used, TRT-LLM will maintain a map from token prefixes to candidate draft sequences. For example, the 3-gram ["The ", " future ", " is"] could map to the draft sequence [" bright", " because"]. The prefixes are token sequences that are extracted from the prompt and the tokens generated by the target model. The NGram pool and matching procedure can be tuned with the following options:

* `max_draft_len`: Maximum draft candidate length.
* `max_matching_ngram_size`: Maximum prompt suffix length to match with keys in the pool.
* `is_public_pool`: If true, a single ngram pool is shared for all requests. Otherwise, each request has its own ngram pool.
* `is_keep_all`: If true, draft candidates will be retained in the pool forever. Otherwise, only the largest draft candidate is retained.
* `is_use_oldest`: If true, the oldest draft candidate is always proposed for a given match. Otherwise, the newest draft candidate is used. Only applicable if `is_keep_all == True` because `is_keep_all == False` means we'll only ever have a single value for each key.

```python
from tensorrt_llm.llmapi import NGramDecodingConfig

speculative_config = NGramDecodingConfig(
    max_draft_len=3, max_matching_ngram_size=4, is_public_pool=True)

llm = LLM("/path/to/target_model", speculative_config=speculative_config, disable_overlap_scheduler=True)
```

### MTP

MTP is supported by DeepSeek models and other architectures that ship native MTP modules, including Qwen3.8 MoE, Qwen3.5 MoE, and Step-3.x. MTP can be tuned with the following configuration options:

* `max_draft_len`: Maximum draft candidate length.
* `use_mtp_vanilla`: Force vanilla MTP instead of MTP-Eagle for a checkpoint with one MTP layer (default: `False`).
* `use_relaxed_acceptance_for_thinking`: If true, use relaxed decoding for reasoning models in the thinking phase. In this mode, speculation requirements are relaxed for the thinking phase - a draft token may be accepted if it appears in a candidate set constructed with `relaxed_topk` and `relaxed_delta`.
* `relaxed_topk`: The top K tokens are sampled from the target model's logits to create the initial candidate set for relaxed decoding.
* `relaxed_delta`: Used to further filter the top K candidate set for relaxed decoding. We remove tokens `t` for which `log(P(top 1 token)) - log(P(t)) > relaxed_delta`.

```python
from tensorrt_llm.llmapi import MTPDecodingConfig

speculative_config = MTPDecodingConfig(max_draft_len=3)

llm = LLM("/path/to/deepseek_model", speculative_config=speculative_config)
```

The number of MTP layers is read from the checkpoint, rather than selected with
`num_nextn_predict_layers`. That input name is deprecated: when supplied, it acts
as an alias for `max_draft_len` only if the `max_draft_len` key is absent. If both
keys are present, the deprecated value is ignored, even when `max_draft_len` is
`null`.

A checkpoint with exactly one MTP layer runs MTP-Eagle unless
`use_mtp_vanilla=True`; a checkpoint with multiple MTP layers runs vanilla MTP.
MTP-Eagle can reuse its MTP layer for multiple draft steps. The current
checkpoint resolver caps vanilla MTP's requested `max_draft_len` at the number
of available MTP layers. For linear drafting (`use_dynamic_tree=False`), omitting
`max_draft_len` uses all checkpoint MTP layers in vanilla MTP and one draft step
in MTP-Eagle. Dynamic-tree drafting (`use_dynamic_tree=True`) requires an explicit
`max_draft_len` and a positive `dynamic_tree_max_topK`; it has no omitted-length
default.

By default, MTP-Eagle skips unused MLP rows on the first linear draft step for eligible batches with context requests.
This applies to Qwen3-Next and the dense and MoE variants of Qwen3.5, including their multimodal models.
For example, `max_draft_len=3` lets MTP-Eagle reuse one layer for three draft steps.
Attention still writes the KV cache for every input row.
The MLP processes the last prompt row of each context request and the last accepted row of each generation request.
The layer returns one row per request to the LM head and the next draft step.

Use BF16 hidden states. Set tensor, context and pipeline parallelism to one.
Leave attention data parallelism, guided decoding and the suffix automaton off.
You can leave decode CUDA graphs enabled. They do not capture the context draft step.

Set `TLLM_LOG_LEVEL=INFO` before startup.
Look for `Draft step 0 picks` to check the row count and whether the epilogue ran.
See [Draft layer row picking](#draft-layer-row-picking) for the opt-out switch.

MTP can be combined with the [Suffix Automaton enhancement](#suffix-automaton-sa-enhancement) for improved acceptance rates on repetitive content. See the SA section below for details.

### PARD

PARD (PARallel Draft) is a target-independent speculative decoding method that predicts all draft tokens in a single forward pass using mask tokens. Unlike MTP or EAGLE 3 which generate drafts one token at a time, PARD produces K draft tokens in parallel.

Reference: [PARD: Parallel Drafting for Speculative Decoding](https://arxiv.org/pdf/2504.18583)

* `max_draft_len`: Maximum draft candidate length.
* `speculative_model`: Path or HuggingFace model ID for the PARD draft model.
* `mask_token_id`: Token ID used as the mask token for parallel prediction. If not set, it is read from the draft model config.

```python
from tensorrt_llm.llmapi import PARDDecodingConfig

speculative_config = PARDDecodingConfig(
    max_draft_len=4, speculative_model="/path/to/pard_model")

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

PARD can be combined with the [Suffix Automaton enhancement](#suffix-automaton-sa-enhancement) for improved acceptance rates on repetitive content. See the SA section below for details.

### DFlash

DFlash is a target-dependent speculative decoding method that uses hidden states from specific target model layers as cross-attention context in the draft model to predict multiple draft tokens in parallel.

Reference: [DFlash: Distilled Flash Speculative Decoding](https://arxiv.org/pdf/2602.06036)

* `max_draft_len`: Maximum draft candidate length.
* `speculative_model`: Path or HuggingFace model ID for the DFlash draft model.
* `mask_token_id`: Token ID used as the mask token for parallel prediction. If not set, it is read from the draft model config.
* `target_layer_ids`: List of target model layer indices whose hidden states are captured for cross-attention in the draft model. If not set, read from the draft model config.
* `attention_backend`: Cross-attention backend for the draft model, independent of the drafter's standard attention modules. `"VANILLA"` (the default) uses FlashAttention with a contiguous context K/V cache and runs anywhere. `"TRTLLM"` uses TRTLLM-Gen FMHA (via FlashInfer) over a paged context K/V cache held by the KV cache manager (see [Draft KV cache](#dflash-draft-kv-cache)) and supports SM100/SM103 only. `"FA4"` uses the flash-attn CuTe DSL kernels on the same paged cache and supports SM90 only.

```python
from tensorrt_llm.llmapi import DFlashDecodingConfig

speculative_config = DFlashDecodingConfig(
    max_draft_len=4,
    speculative_model="/path/to/dflash_model",
    attention_backend="TRTLLM",
)

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

#### DFlash drafts of another width

A DFlash draft can have a hidden size other than its target's, usually a smaller
one, as trained and exported by Model Optimizer or SpecForge. Its config sets
`target_hidden_size` to the target's hidden size, and its checkpoint has these
weights:

* `input_adapter.weight` with shape `[hidden_size, target_hidden_size]`, which
  maps the target's token embeddings to the draft's width.
* `output_adapter.weight` with shape `[target_hidden_size, hidden_size]`, which
  maps the draft's output back to the width of the target's LM head.
* `fc.weight` with shape `[hidden_size, len(target_layer_ids) * target_hidden_size]`,
  as for any DFlash draft.

Both adapters are bias-free. A checkpoint that misses one of these fails at
startup or at load time with an error that names it. Only plain DFlash drafts
can differ in width from the target. DFlash 2, LiLiCorr, DSpark and Laguna
drafts reject such a config.

When the draft is narrower than the target and runs on one GPU,
TensorRT LLM folds `output_adapter` into the LM head. This needs a BF16 draft
and an unquantized BF16 target LM head without a bias or LoRA. At load time,
TensorRT LLM multiplies the two weights into a folded head of shape
`[vocab_size, hidden_size]`. The folded head is a separate tensor in GPU
memory, next to the target's LM head. The draft logits then come from one GEMM
that reads `hidden_size` instead of `target_hidden_size` values for each
vocabulary entry. For example, Qwen3-8B has a vocabulary of 151936 and a
hidden size of 4096. For a draft with `hidden_size` 2048, the folded head uses
about 620 MB. Each draft step reads it instead of the 1.24 GB target head.
The fold changes the BF16 rounding of the draft logits, so the draft tokens
and the output can change. The target still verifies each draft token. Other
configurations, and `TRTLLM_DFLASH_FOLD_LM_HEAD=0`, keep the two GEMMs. At
load time, an info log line tells whether TensorRT LLM folds `output_adapter`.
If it does not, the line gives the reason.

The folded head decreases the GPU memory that is available for the KV cache.
In the Qwen3-8B example, with the default `free_gpu_memory_fraction` of 0.9,
the KV cache gets about 560 MB less. A disaggregated context server does not
read the folded head. Set `TRTLLM_DFLASH_FOLD_LM_HEAD=0` on such a server, or
when the KV cache is too small for your batch size.

#### DFlash draft KV cache

With `attention_backend="TRTLLM"`, TRTLLM target attention, and the default
`KVCacheManagerV2`, the drafter's layers are allocated in the target's KV cache
manager. Target and draft layers share one page table, so one KV budget covers
both and each request's draft pages are allocated, padded and freed with its
target pages. The draft layers keep the drafter's own dtype, so an FP8 target KV
cache (`kv_cache_config.dtype: fp8`) is paired with a BF16 draft cache, unless
the drafter declares another pool dtype (`draft_kv_dtype`, for example FP8 E4M3
latents for an MLA drafter).

In disaggregated serving, direct worker launches require
`TRTLLM_DISAGG_SHARED_DRAFT_KV=1` (or `auto`, which shares wherever the layout
allows it) on both the context and generation workers to enable shared
draft-KV transfer. The `disaggregated_mpi_worker` launcher enables this setting
automatically when its config lists both context and generation servers, both
enable compatible speculation, and they shard attention alike: the same
`tensor_parallel_size`, where `enable_attention_dp` counts as 1 because every
rank keeps all KV heads. A config that lists only one side (for example, a
context-only MPI world) leaves sharing off unless the variable is `1`. A
two-sided config with attention DP on both sides and different
`tensor_parallel_size` values shards attention alike too, so it also shares;
set `TRTLLM_DISAGG_SHARED_DRAFT_KV=0` to keep separate draft KV caches.

When sharing is enabled, the context server's draft pages are transferred to
the generation server with the target pages, so the drafter starts generation
with the prompt context instead of an empty one. This requires the draft layers
to have the target's rank-local KV-head count; the draft dtype and head
dimension may differ, except that an NVFP4 target KV cache requires an
identical draft layout unless both caches are K-only (MLA). Both servers must
use the same layout.

Hybrid recurrent/attention targets whose cache manager opts in (Kimi K3) also
hold a standalone DSpark drafter's layers, after their own. In every case the
drafter decides whether it shares: it declares whether its block attention reads
the manager's pages at the run's `tokens_per_block`
(`DFlashForCausalLM.reads_managed_ctx_pages`). By default only
`attention_backend="TRTLLM"` does, at the page sizes its trtllm-gen kernels
support; a drafter whose other backends read paged context declares that itself.

The drafter keeps a separate draft KV cache manager instead when any of the
following applies: context parallelism larger than 1 (helix context parallelism
is shared only with a drafter that reads a helix-sharded context), a per-layer
KV-head count on the target or drafter, a specialized KV cache manager that does
not opt in (for example, most hybrid Mamba models), Gemma 4 hybrid attention, or,
in disaggregated serving, a draft layout
that cannot be transferred with the target's. When the layers are shared, the
worker log reports `target and draft KV layers share one KV cache manager` at
startup.

#### Prefix-cache hits (`context_recompute_tail`)

DFlash and standalone DSpark drafters attend to K/V projected from target hidden states, and
the target only produces hidden states for tokens it runs a forward on. With KV-cache block
reuse on, a request that hits a cached prefix skips those tokens, so the drafter sees only the
uncached tail of its prompt and the acceptance length drops on every hit. A draft KV pool paired
with the target's block reuse, separate or sharing the target's KV cache manager (above), hands
the reused prefix's draft K/V back with the target's pages, but acceptance still drops on hits:
on MiniMax-M3.1-Flash with 8000-token prompts, cold AL 4.56 fell to 4.10 on repeats at tail `0`
and to 4.35 at the drafter's window, the same for both pool layouts. The tail trades TTFT for
acceptance in either layout.

`context_recompute_tail` (on `DFlashDecodingConfig` and `DSparkDecodingConfig`) caps the reuse
claim so the target recomputes the last tokens of the prompt:

* `0` (default): no recompute; the full cached prefix is reused.
* a positive `N`: the last `N` prompt tokens are recomputed, rounded so the reused prefix ends on
  a block boundary. A tail of the drafter's attention window gives the drafter the inputs it
  would see without reuse; the recomputed target K/V can still differ numerically from a cold
  prefill, so the output need not match it token for token.
* `-1`: a prefix hit re-prefills the whole prompt.
* `null`: resolved from the drafter config, differently per drafter:
  * DSpark checks each layer: the tail is the widest attention window over the layers, or `-1`
    when any layer uses full attention or the drafter is MLA-shaped (`0` for the embedded
    DeepSeek-V4 drafter).
  * DFlash reads only the drafter-wide `dflash_config.use_swa` and `swa_window_size`: the tail is
    `swa_window_size` when `use_swa` is set, else `-1`. Per-layer `layer_types` are not
    consulted, so a DFlash drafter that mixes sliding-window and full-attention layers resolves to
    the window; set `-1` explicitly for it.

The recomputed tokens cost TTFT and prefill throughput on every hit and are not loaded from a
KV connector. A disaggregated context server recomputes only when the draft layers share the
target's KV cache manager, since only then do its draft pages reach the generation server. The
`KVCacheManagerV2` requires the `all_reusable` block-reuse policy; the V1 manager requires
chunked prefill and no sliding-window target layers. Otherwise the managers disable the tail with
a warning.

[DFlash 2](https://inco.ai/blog/dflash2/) is also supported. The same `DFlashDecodingConfig` can be used for DFlash 2; no extra arguments are required.

[LiLiCorr](https://arxiv.org/abs/2608.20530) checkpoints use the same
`DFlashDecodingConfig`. The draft checkpoint selects LiLiCorr through
`architectures: ["LiLiCorrDraftModel"]`, `dflash_config.projector_type: "lilicorr"`,
or `dflash_config.lilicorr_enabled: true`.
Its candidate scorer correlates the per-position top-k proposals before target
verification. Load the matching target separately through `LLM(model=...)` and
set `speculative_model` to the drafter. Both models must share the token vocabulary
and embedding width; the captured target layers must match the drafter's training.
The drafter currently uses the generic GQA DFlash backbone; MLA and Laguna-specific
draft layers require separate adapters.

Set `max_draft_len` to at most `block_size - 1`; for an eight-position checkpoint,
use up to seven draft tokens. Projection quantization follows the checkpoint's
global or per-module metadata, including excluded modules. The loader accepts
dense, FP8, NVFP4 and W4A16 NVFP4 projections. Backbone QKV projections must remain
unquantized; checkpoints with quantized backbone QKV are rejected during loading.
It preserves a checkpoint-owned output head when `has_own_lm_head` is set. Grouped
convolutions are loaded when declared by the checkpoint. Draft attention is
non-causal, including symmetric windows on sliding-attention layers; causal
LiLiCorr checkpoints are rejected. The draft attention backend retains the
hardware restrictions listed above.

LiLiCorr builds proposal rows along a greedy candidate path. With stochastic draft
sampling, a sampled token can differ from the predecessor used to score the next
row. Rejection sampling uses the actual proposal distributions, preserving the
target distribution, but acceptance can decrease.

### User-provided drafting

```{warning}
User-provided drafting is deprecated and will be removed in January 2027.
```

A completely user-defined drafting method can be supplied with a `UserProvidedDecodingConfig` that includes
* `max_draft_len`: Maximum draft candidate length.
* `drafter`: An object of type `Drafter` that implements the `prepare_draft_tokens` method (see [User-provided drafting](speculative-decoding.md#user-provided-drafting) 7.)
* `resource_manager`: An optional `ResourceManager` object (see [User-provided drafting](speculative-decoding.md#user-provided-drafting) 4.)

```python
from tensorrt_llm.llmapi import UserProvidedDecodingConfig

speculative_config = UserProvidedDecodingConfig(
    max_draft_len=3, drafter=MyDrafter())

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

## Suffix Automaton (SA) Enhancement

The Suffix Automaton (SA) is a model-free, GPU-based pattern-matching draft enhancer. It finds suffix matches in previously generated tokens and proposes draft tokens when the match is long enough. SA is very accurate when it matches (exact pattern repetition), while neural methods are better for novel content — combining them gives the best of both worlds.

SA can be combined with the following speculative decoding techniques:

* **MTP** (`MTPDecodingConfig`)
* **EAGLE 3** (`Eagle3DecodingConfig`)
* **PARD** (`PARDDecodingConfig`)

To enable SA combination, set `sa_config=SAEnhancerConfig(...)` on the speculative config. The `threshold` field controls the minimum suffix match length required to override the neural draft (default: 4).

```python
from tensorrt_llm.llmapi import Eagle3DecodingConfig, SAEnhancerConfig

speculative_config = Eagle3DecodingConfig(
    max_draft_len=4,
    speculative_model="/path/to/eagle3_model",
    sa_config=SAEnhancerConfig(threshold=4))

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

SA can also be used as a standalone speculative decoding technique via `SADecodingConfig`:

```python
from tensorrt_llm.llmapi import SADecodingConfig

speculative_config = SADecodingConfig(max_draft_len=4)

llm = LLM("/path/to/target_model", speculative_config=speculative_config)
```

## Advanced runtime controls

### Batch-size-based draft lengths

These batch-size controls are advanced options; `draft_len_schedule` is an **experimental developer interface**. Use them with the mode and configuration restrictions below. `max_concurrency` and `draft_len_schedule` are mutually exclusive: configure one at startup, and the runtime selects the draft length for each scheduled batch.

Dynamic draft lengths are supported for the following linear drafting modes:

| Configuration | Supported execution mode |
| --- | --- |
| `MTPDecodingConfig` | One-model MTP and MTP-Eagle |
| `Eagle3DecodingConfig` | One-model EAGLE 3 |
| `DraftTargetDecodingConfig` | One-model draft/target |
| `PARDDecodingConfig`, `DFlashDecodingConfig` | PARD and DFlash |
| `SADecodingConfig` | Standalone Suffix Automaton (SA) |

Here, one-model execution runs the target and drafter in one engine; it can still load a separate draft checkpoint. These controls do not provide support for legacy two-model execution paths. For EAGLE 3 and MTP, leave `use_dynamic_tree=False`.

Schedule keys are **inclusive upper bounds** on the scheduled batch size, including context and generation requests. The runtime uses the first key greater than or equal to the batch size. Above the largest key, the draft length is zero and speculation is disabled. For example:

```yaml
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 3
  speculative_model: /path/to/eagle3_model
  draft_len_schedule:
    4: 3
    8: 2
```

This uses three draft tokens at batch sizes 1–4, two at batch sizes 5–8, and disables speculation at batch size 9 and above. Speculation can resume when the batch size decreases.

Specify an explicit `max_draft_len` and a nonempty schedule. Keys must be positive integers, values must be nonnegative integers no greater than `max_draft_len`, and the smallest key must map exactly to `max_draft_len`. For example, `max_draft_len: 4` with `{8: 2, 32: 1}` is rejected. With CUDA graphs enabled (`cuda_graph_config` is not `None`), setting a schedule automatically enables `cuda_graph_config.enable_padding` and merges its keys into `cuda_graph_config.batch_sizes` for graph coverage.

`max_concurrency=N` is a shortcut for a cutoff: for the supported modes above, it is translated to `draft_len_schedule: {N: max_draft_len}`. There are current limitations to this shortcut:

* Set `max_draft_len` explicitly for MTP. If it is inferred later from the checkpoint, the translation is not repeated and the cutoff is ignored.
* Rebuilding a translated configuration from serialized arguments loses the private translation marker and raises the mutual-exclusion error. This happens when applying model defaults (including Qwen3-Next, Qwen3.5, DeepSeek-V4, Nemotron-H, and Gemma 4) and when converting `decoding_type: Eagle` to `Eagle3`. Use an explicit `draft_len_schedule` with `max_draft_len`, and use `Eagle3` directly.

For a cutoff at batch size four with three draft tokens, replace the example's schedule with `{4: 3}` and keep `max_concurrency` unset. This avoids the shortcut's translation limitations. For MTP, choose a `max_draft_len` supported by the checkpoint.

Other drafting configurations differ:

* On the built-in GDN models, linear MTP schedules require the V2 KV cache manager for replay.
  GDN MTP replay, Triton cached replay, and fused verification support scheduled widths.
  FlashInfer ring replay requires a fixed draft length, including when using an acceptance-rate cutoff.
  With `TRTLLM_USE_GDN_FLASHINFER_REPLAY=1`, an incompatible request falls back to Triton.
  The `force` setting reports an error. Modeling V2 targets apply their own routing restrictions.
* Deprecated NGram honors `max_concurrency`, but its drafter interprets schedule keys as lower bounds instead of the upper bounds described above. Do not use `draft_len_schedule` with NGram.
* Deprecated user-provided drafting returns the supplied drafter unchanged. Fields on `UserProvidedDecodingConfig` are not forwarded to it; configure a custom `Drafter` directly and account for its schedule semantics.
* DSpark does not implement these batch-size controls. Do not rely on either field to adjust or disable DSpark drafting.

### Acceptance-rate cutoff

For configurations that support disabling speculation, set both `acceptance_rate_window_size=N` (a positive integer) and `acceptance_rate_threshold` (between 0 and 1) to enable the rolling acceptance-rate cutoff. After at least `N` recorded samples, speculation is disabled permanently for that executor once the average of the latest `N` recorded acceptance ratios falls below the threshold. Unlike the batch-size cutoff, this does not re-enable speculation when conditions improve.

```{warning}
The cutoff can underestimate acceptance when a batch-size schedule shortens the draft: it can divide the accepted-token count by the larger reserved draft-token count instead of the number actually verified in that iteration. With the schedule above at batch size 5, accepting both verified draft tokens per request can therefore record `2/3`. A window of 1 and a threshold of `0.9` then permanently disable speculation even though every verified draft token was accepted.

Dynamic trees have the same limitation: the recorded denominator can be the total tree-token budget rather than the verified path length. For example, accepting a complete six-token path in a 60-token tree can record `6/60`, causing a threshold above `0.1` to permanently disable speculation.

Leave the acceptance-rate cutoff disabled when using dynamic trees, `draft_len_schedule`, or `max_concurrency` in the current implementation.
```

The feature is disabled when the window is unset or zero, or the threshold is unset. Model-specific restrictions still apply; for example, Kimi K3 helix rejects these acceptance-rate options.

## Usage with `trtllm-bench` and `trtllm-serve`

```{eval-rst}
.. include:: ../_includes/note_sections.rst
   :start-after: .. start-note-config-flag-alias
   :end-before: .. end-note-config-flag-alias
```

Speculative decoding options must be specified via `--config config.yaml` for both `trtllm-bench` and `trtllm-serve`. All speculative decoding options can be specified in this YAML file. An additional `decoding_type` option is used to specify the type of speculation to use. The available options are:

* `MTP`
* `Eagle3`
* `NGram` (deprecated; use `SA` instead)
* `Draft_Target`
* `PARD`
* `DFlash`
* `SA`

> Note: The PyTorch backend supports only `Eagle3`. `decoding_type: Eagle` is accepted as a backward-compatible alias for `Eagle3`, but EAGLE (v1/v2) draft checkpoints are incompatible.

The rest of the argument names/valid values are the same as in their corresponding configuration class described in the Quick Start section. For example, a YAML configuration could look like this:

```yaml
# Using a HuggingFace Hub model ID (auto-downloaded)
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 4
  speculative_model: yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
```

```yaml
# Or using a local path
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 4
  speculative_model: /path/to/draft/model
```

```yaml
# Dynamic tree mode
max_batch_size: 4
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 6
  speculative_model: /path/to/eagle3_model
  use_dynamic_tree: true
  dynamic_tree_max_topK: 10
  max_total_draft_tokens: 60
```

```yaml
# SA combination: enable Suffix Automaton enhancement with any supported technique
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 4
  speculative_model: /path/to/draft/model
  sa_config:
    threshold: 4
```

```{note}
The field name `speculative_model_dir` can also be used as an alias for `speculative_config.speculative_model`. For example:

    speculative_config:
      decoding_type: Eagle3
      max_draft_len: 4
      speculative_model_dir: /path/to/draft/model
```

### Penalties, logit bias and bad words

One-model speculative decoding covers MTP, EAGLE 3, PARD, DFlash, DSpark, Draft/Target and standalone SA. In these modes admission rejects a request that applies an occurrence penalty, an embedding bias or bad words unless the speculative config sets `enable_penalty: true`. An occurrence penalty applies when `repetition_penalty` is not 1.0, or `presence_penalty` or `frequency_penalty` is not 0.0. The bias is `embedding_bias` in the LLM API. In `/v1/completions` and `/v1/chat/completions` it is `logit_bias`, with each value within [-100, 100]. Bad words are `bad` and `bad_token_ids`. `/v1/responses` ignores `logit_bias` and the occurrence penalties.

Dynamic trees (except EAGLE 3 with `dynamic_tree_max_topK: 1`), relaxed acceptance for thinking and standalone SA reject these requests also when the flag is on. A request can bias at most 1024 tokens and carry at most 256 bad words of at most 16 tokens each.

The flag is a prototype and applies to the whole deployment. It allocates the per-slot occurrence workspace up front, so a request cannot turn it on. It also slows requests that use none of these options. Each decode step edits a float32 copy of the target logits. The flag also turns off the `temperature_only` CUDA graphs and vocabulary-sharded target sampling. A configuration whose `cuda_graph_config.sampling_variants` lists `temperature_only` is rejected when the flag is on. Remove `temperature_only` from that list before you enable the flag. If it is the only entry, omit `sampling_variants` or list another variant, because the list cannot be empty. Keep the flag off unless clients send these options. See [Sampling](sampling.md) for how each option affects acceptance.

```yaml
# MTP with penalties, logit_bias and bad words
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
  enable_penalty: true
```

### CUDA graph sampling variants

One-engine speculative decoding captures its decode CUDA graphs once per sampling variant: `greedy` for
batches whose requests all decode greedily and none asks for
[target logprobs](sampling.md#get-per-token-logprob-of-the-target-model), `advanced` for batches with a sampled request (one whose
temperature, top-k, top-p or min-p does not resolve to greedy decoding; a seed or a penalty alone does not),
and `temperature_only` for sampled batches whose sampled requests set only a temperature. `temperature_only`
needs target tokens sampled from vocabulary-sharded logits: MTP-Eagle one-model decode on a model with the
spec-decode fast paths (today Qwen3.5 checkpoints on SM 10.0/10.3 GPUs) with tensor parallelism and without
attention DP, relaxed acceptance or `watermark_config`, or a DSpark draft embedded in the target checkpoint (the
DeepSeek-V4 family) with tensor parallelism or with attention DP and `enable_lm_head_tp_in_adp`. Neither works with
rejection sampling or penalties; elsewhere the first CUDA graph capture rejects it.
`cuda_graph_config.sampling_variants` (prototype) captures only the listed variants, which shortens startup
and saves graph memory:

```yaml
cuda_graph_config:
  enable_padding: true
  sampling_variants: [advanced]
```

- Without `temperature_only`, temperature-only batches replay the `advanced` graphs.
- Without `greedy`, greedy batches replay the sampled graphs (`temperature_only` if listed, else `advanced`)
  and still decode greedily, at a cost: they add sampling-parameter and RNG-state uploads, take the sampled
  path in eager steps too, and on the `advanced` graphs exact ties can break differently than on the `greedy`
  graphs. They also lose the argmax fast paths: with rejection sampling, argmax drafting and its LM-head-TP
  path; and the vocabulary-sharded target argmax where the model has one. Models with the spec-decode fast
  paths, and embedded DSpark drafts, keep that argmax by listing `temperature_only`, unless they use rejection
  sampling; DFlash with tensor parallelism keeps its shard selection when it runs without rejection sampling
  and with `advanced_sampling_mode: no_topk_no_topp`.
- Without `advanced`, a sampled batch that `temperature_only` does not serve runs eagerly, and the first one
  logs a warning. Under attention DP, every rank then runs that step eagerly.

### DSpark attention projection precision

`TRTLLM_DSPARK_LINEAR_BACKEND=bf16|fp8` selects the attention projection
weight binder of the embedded DeepSeek-V4 DSpark drafter. When unset, projections
use FP8 on SM107 with TP=1 or attention DP, and BF16 otherwise. Set `bf16` to use
dequantized BF16 weights. An explicit `fp8` selection requires TP=1 or attention
DP. Validate accuracy and acceptance length on your workload before opting into
FP8 on other GPUs.

DeepSeek-V4.1 uses BF16 fallback weights and rejects an explicit `fp8` selection.
With the variable unset, eligible batched attention-DP steps on SM100 and SM103
use the checkpoint's MXFP8 attention and capture projections. Set `bf16` to
disable these attention-DP MXFP8 projections. The sharded attention-TP fast
path uses the attention modules' native FP8 weights separately.

### DSpark draft attention on GB300

The native BF16 operator on GB300 (SM103) accepts eligible eight-head calls
at per-rank batch sizes 1–4 and 8 or larger. DeepSeek-V4.1 attention TP also
limits its fused caller to `batch × draft tokens <= 64`. To use CuTe DSL, set
`TRTLLM_ENABLE_DSPARK_SM103_H8=0` before engine creation. The default enables
the native kernel, as do `1` and `true`. CuTe-eligible calls use CuTe DSL if
the native operator is unavailable or declines the call. The engine requires
a build that supports its GPU. CUDA Graph replay keeps the path selected at
capture time.

On SM103, the following paths run automatically for eligible draft steps.

- For single-token queries with 64 heads and 128-token pages, K64 attention runs
  above half the available SM count in requests per rank. If compilation fails,
  that grid size and PDL mode use ordinary attention for the rest of the process.
- Strict acceptance and generation preparation use multiple CTAs from 64
  requests for draft lengths 1 and 3.
- The BF16 add-base argmax head uses a wider tile from 256 rows.
- With attention DP, eligible local MoE post updates fold into the next stage
  at 64–1,023 rows or into the final head at 64–1,536 rows. Only a split
  stage entry can consume unreduced local expert rows.

### DSpark stage-0 token table

The optional DeepSeek-V4.1 stage-0 token table is on by default on SM107 and
off elsewhere; set `TRTLLM_DSPARK_STAGE0_TABLE` to `1` or `0` to override the
default. Without the table, stage 0 computes the projections live. The table
requires an SM100-family GPU (SM100, SM103 or SM107), attention TP, batch-one
CUDA graphs, split mHC boundaries, and a fused all-reduce workspace at every
draft stage. It supports the Vanilla Markov head and the mode without a Markov
head. Use a quoted `"1"` or `"0"` when setting it through `env_overrides`.

For the 512-dimensional head with 64 RoPE dimensions and four residual
streams, the table uses `(vocab_size + 1) * (1152 * local_heads + 1248)`
bytes per GPU. For DeepSeek-V4.1 this is about 1.26 GiB at TP8, 2.37 GiB at TP4,
and 4.59 GiB at TP2. The allocation reduces memory available for the KV cache.
Look for the `stage-0 token table` log line to confirm that validation accepted
the table.

On SM103, the drafter automatically selects a fused kernel for a validated
table with hidden size 5120 and four residual streams. It builds the block
embeddings, RoPE phases and stage-0 attention inputs in one launch.
It preserves the BF16 table values and validated FP32 RoPE arithmetic.
Unsupported inputs and `FAST_MATH` builds use separate preparation and gather
kernels when the table is available.

On SM103, the embedded DSpark draft head automatically omits the final
residual write at the fused TP MoE boundary. The head consumes only the
normalized output, which keeps the existing BF16 rounding order.

The first RL weight refit disables the enabled table and retires the
one-generation speculative CUDA graphs that might read it. Those captures
run eagerly for the rest of the process. Leave this table and the Markov bias
table below disabled to retain batch-one graph replay across refits; on SM107
that takes `TRTLLM_DSPARK_STAGE0_TABLE=0`.

### DSpark Markov bias table

Set `TRTLLM_DSPARK_MARKOV_TABLE=1` to build the optional DeepSeek-V4.1 Markov
bias table. It is off by default on every GPU. The variable takes the same
values as `TRTLLM_DSPARK_STAGE0_TABLE`; set the same value on every rank. The
table serves drafts that return their distributions (`use_rejection_sampling`)
without `enable_confidence_scheduling`, with the Vanilla Markov head,
attention TP, a batch-one CUDA graph and `max_batch_size` 1.

The table holds the Markov bias of every anchor token:
`(vocab_size + 1) * vocab_size` values in the dtype of the Markov weights,
about 62 GiB per GPU for FP32 weights and a 129,280-token vocabulary. The
drafter builds it after loading the weights and before sizing the KV cache,
which shrinks by the table's size, and only when at least twice that size is
free; otherwise it computes the biases live. At each draft position, one table
row then replaces the projection of the anchor's Markov embedding through
`markov_w2` (a GEMV over the whole vocabulary) and the gather of the next
anchor's embedding. On SM103 with FP32 weights, each position's kernel also
selects the previous position's token. The draft tokens and corrected logits
are bitwise the same as those of the live computation. Look for the
`Markov table ready` log line to confirm that the table is in use.

The first RL weight refit drops the table and retires the same
one-generation speculative CUDA graphs as the stage-0 table does, so
batch-one graph replay survives refits only while both tables are off.

### DSpark Markov chain on SM103 (B300 and GB300)

DeepSeek-V4.1 uses the native Markov hop for eligible batch-one greedy drafts
on SM103. The path was tuned and validated on GB300 for a local full-vocabulary
head, a Markov projection width of 256, 2–8 draft positions, and 4096 to 131072
vocabulary entries. It uses the existing BF16 projection and FP32 score
addition. Each hop also writes the embedding for the following hop. When the
worker requests next-step inputs, the chain writes the bonus and draft tokens
in the same order as the standard preparation path.

Other architectures and shapes, vocabulary-sharded heads, attention-DP
group-split heads, and builds that enable `FAST_MATH` use their existing paths.

### Experimental multi-step DSpark CUDA graph

Set `TRTLLM_DSPARK_MULTISTEP_GRAPH=1` to request eight-step decode on SM103
with DeepSeek-V4.1 Modeling V2. The default is off. The switch accepts
`1/true/on/yes` and `0/false/off/no` in any case. Empty values disable it.
Other values raise a configuration error. Set the same value on every rank
through `env_overrides` or the launcher. Before warmup, pure TP ranks check
their settings once. If they disagree, all ranks use single-step decode.

The overlap scheduler publishes the first token before grouping steps.
Each group runs one ordinary step and exactly seven follow-ups in one
additional CUDA graph launch. Each follow-up uses the previous step's
accepted tokens and drafts. The sampler stages the final tokens and combined
offset for the next forward. The executor commits the saved results in order
and reclaims unused KV capacity.

Use the following settings for multi-step decode.

- Use an embedded DSpark draft with the target's KV manager,
  `kv_cache_config.use_kv_cache_manager_v2=True`, `max_batch_size=1` and
  overlap scheduling. Use pure TP without attention DP, PP or CP.
- Enable a batch-one decode graph without LoRA, M-RoPE, host callbacks
  or external input copies. Disable disaggregated serving, KV connectors,
  KV cache events, guided decoding, acceptance-rate gating, step folding
  and confidence scheduling.
- Disable `enable_iter_perf_stats` and `return_perf_metrics`. These metrics
  require individual forward and sampling boundaries.
- Use a non-streaming greedy request that ignores EOS and has no stop
  sequences. Do not request log probabilities, generation logits or additional
  outputs. Use the full draft length.

The scheduler assigns sequence slots. Only slot zero supports multi-step
decode. Other slots fall back to single-step decode. With overlap scheduling
and `max_batch_size=1`, two slots typically alternate, so about half of
otherwise eligible requests can use the graph.

All TP ranks must agree on the KV reservation and parent graph. The executor
uses single-step decode if the request lacks token or KV capacity.
It also falls back if the group can cross `short_long_seq_len_threshold`
after accounting for speculative KV headroom. Look for
`Multi-step CUDA graph launched` to confirm activation.

### Packed FP4 MLA wave planning

`TRTLLM_FP4_MLA_PACKED_WAVE_PLAN=1` enables the optional wave-simulation
planner for packed FP4 MLA decode. The default is disabled (0); the
rule-based split plan remains active. Validate end-to-end latency on the
serving workload before enabling wave simulation.

### Draft layer row picking

Draft layers that support `pick_rows` write the draft KV cache for every input
row. After attention, they process the last prompt row of each context request
and the last accepted row of each generation request. This applies to the first draft step of
MTP-Eagle and single-layer EAGLE 3 one-model drafting, and to each layer of
vanilla MTP. Vanilla MTP skips `pick_rows` under attention data parallelism.
MTP-Eagle skips `pick_rows` with the step-0 epilogue unless the layer supports compact output in that path.

For eligible batches with context requests, [Qwen3Next-based MTP-Eagle](#mtp) can use
`pick_rows` with or without the step-0 epilogue.
The draft loop uses the original row indices for position IDs, including in the step-0 epilogue.

Set `TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1` before model creation to disable
`pick_rows`, including Qwen context row selection.
The switch also accepts `true`, `yes` and `on`.
An unset or empty value, `0`, `false`, `no` or `off` permits row selection.
The parser ignores case and surrounding whitespace. Other values raise `ValueError`.
The switch leaves generation-only `kept_rows` unchanged. Dense MLP and MoE kernels can round
differently when the row count changes. This can change draft tokens.

### Native host loop acceleration (opt-in)

The one-model speculative sampler and `PyExecutor._accumulate_spec_dec_stats`
include optional C++20 nanobind host loops (`tensorrt_llm.bindings.internal.spec_host`)
preserving bitwise identical behavior for standard integer or unset `py_end_id`. All
paths default to **OFF**. Switches accept
`1`/`true`/`yes`/`on` to enable and `0`/`false`/`no`/`off` to disable; empty values
are treated as unset (inheriting `TLLM_SPEC_HOST_ACCEL`), and unrecognized values log
a one-time warning and are ignored:

* `TLLM_SPEC_HOST_ACCEL`: Master opt-in switch (default `0`).
* `TLLM_SPEC_HOST_FUSED_UPDATE`: Per-loop override for `SpecSampler.update_requests`
  (`fused_update`). Declines and falls back to Python on non-CPU/non-`int32`/non-contiguous
  host snapshots, ragged `verify_lens` steps, target-logprob steps, or non-plain request subclasses
  (`__setattr__`/`__getattr__`/`__slots__`/MRO descriptors).
* `TLLM_SPEC_HOST_SCAN_SAMPLE`: Per-loop override for `SpecSampler.sample_async`
  (`scan_sample2`).
* `TLLM_SPEC_HOST_ACCUMULATE_STATS`: Per-loop override for
  `PyExecutor._accumulate_spec_dec_stats` (a no-op on requests with no verified
  draft tokens, including non-speculative models).

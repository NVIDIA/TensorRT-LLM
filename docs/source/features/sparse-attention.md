# Sparse Attention

- [Overview](#overview)
- [Supported Sparse Attentions](#supported-sparse-attentions)
  - [Sparse MLA](#sparse-mla)
  - [Sparse MQA/GQA](#sparse-mqagqa)
  - [Sparse MHA](#sparse-mha)
- [Supported Algorithms](#supported-algorithms)
  - [Capability Comparison](#capability-comparison)
  - [Algorithm Details](#algorithm-details)
- [Usage with trtllm-bench and trtllm-serve](#usage-with-trtllm-bench-and-trtllm-serve)
- [Further Reading](#further-reading)

## Overview

Sparse attention reduces long-context inference cost by avoiding attention work on
KV entries that an algorithm considers unimportant. TensorRT LLM separates two
parts of that process:

1. An algorithm selects tokens or blocks, or decides which kernel tiles can be
   skipped.
2. An attention implementation consumes that sparse pattern and computes the
   output.

This distinction matters for support. A kernel that can compute sparse MQA/GQA
does not by itself define how a model selects tokens, and therefore is not a
standalone user-facing algorithm.

The user-facing `sparse_attention_config` API is currently prototype and is
supported by the PyTorch execution backend. Each public algorithm has a config
class selected by its `algorithm` field. Model-native algorithms usually read
their geometry from the checkpoint; avoid overriding those values unless the
model-specific guide says they are tunable.

## Supported Sparse Attentions

TensorRT LLM supports sparse computation for MLA, MQA/GQA, and MHA. This
section describes the attention and kernel contracts independently of the
algorithm that produces the sparse pattern. The public algorithms that connect
selectors, cache management, and these attention implementations are listed in
[Supported Algorithms](#supported-algorithms).

### Sparse MLA

Sparse MLA consumes token-level selections against a model-specific shared KV
representation. DeepSeek Sparse Attention selects entries from a low-rank
latent KV cache, while DeepSeek-V4 combines compressed full-head non-RoPE K
with its corresponding RoPE K. Both prefill and generation are supported,
including mixed batches.

| Parameter | Support |
|---|---|
| GPU architecture | SM90, SM100, SM103, SM107, SM120, and SM121 |
| Compute phase | Packed prefill and generation, including mixed batches |
| Attention type | MLA |
| Head counts | Checkpoint-defined |
| Q heads per KV head | Not applicable; the model uses a shared KV representation |
| Head dimensions | DeepSeek-V3.2: QK `192`, V `128`; DeepSeek-V4: QK/V `512` |
| Input dtype | BF16 |
| Input layout | Model-native MLA inputs |
| Output dtype | BF16 |
| KV-cache dtype | BF16 or model- and architecture-specific FP8 |
| KV-cache layout | Paged, model-specific shared KV representation |
| Sparse granularity | Token |
| Attention semantics | Causal self-attention |

`Input dtype` refers to model-native MLA inputs, which remain BF16. The FP8
KV-cache entry and any internal FP8 staging do not indicate raw FP8 model-input
support.

See
[`test_sparse_mla_forward.py`](source:tests/unittest/_torch/attention/sparse/test_sparse_mla_forward.py)
for executable sparse MLA examples.

### Sparse MQA/GQA

The table below compares token-sparse and 128-token block-sparse MQA/GQA. The
token-sparse path accepts a precomputed token list for each KV head and query
token; query heads in the same KV group share that list. The block-sparse path
accepts request-local KV-block selections from a paged HND cache. The shared
page-sparse generation path described under [Sparse MHA](#sparse-mha) also
supports MQA and GQA.

These are attention capabilities, not standalone public
`SparseAttentionConfig` algorithms. A user-facing algorithm must also provide
the selector, metadata, cache management, and backend integration.

| Parameter | Token-sparse | Block-sparse |
|---|---|---|
| GPU architecture | SM100 and SM103 | SM100 and SM103 |
| Compute phase | Packed prefill and generation, including linear draft tokens | Packed prefill and generation, including linear multi-query and mixed batches |
| Attention type | MQA and GQA | MQA and GQA |
| Head counts | Q heads must be divisible by KV heads; no other discrete limit | Q heads must be divisible by KV heads; no other discrete limit |
| Q heads per KV head | At most 32 | `2`, `4`, `8`, or `16` |
| Head dimensions | Q/K/V: `64`, `80`, `128`, or `256` | Q/K/V: `128` |
| Input dtype | BF16 or FP16 | BF16 or E4M3 FP8 |
| Input layout | Fused QKV | Q `[tokens, q_heads, 128]`; paged K/V `[pages, kv_heads, 128, 128]` |
| Output dtype | BF16 or FP16 for every supported head dimension; E4M3 FP8 for head dimensions `64`, `128`, and `256` | BF16 |
| KV-cache dtype | BF16 or FP16 for every supported head dimension; E4M3 FP8 for head dimensions `64`, `128`, and `256` | BF16 or E4M3 FP8 |
| KV-cache layout | Paged cache; page size is a power of two and at least 8 tokens | Paged HND cache with page size `128`; supports shuffled physical pages and strided outer-page storage |
| Sparse granularity | Token | Block (`128` tokens) |
| Attention semantics | Causal self-attention | Causal self-attention with bottom-right or explicit per-request query offsets |

The token-sparse path is JIT-compiled with NVRTC. During linear draft-token
generation, each query has its own causal sparse list, including K/V written
earlier in the same speculative forward.

For an FP8 KV cache, token-sparse Q is quantized to E4M3 during QKV
preprocessing while the model input remains BF16 or FP16. The path supports
both BF16 output with an FP8 KV cache and E4M3 FP8 output.

This is distinct from the block-sparse column: its E4M3 input row is a raw Q/K/V
contract of that dedicated backend. Raw E4M3 fused QKV is not a token-sparse
MQA/GQA input contract.

Backend developers can use
[`test_sparse_mqa_gqa.py`](source:tests/unittest/_torch/attention/sparse/test_sparse_mqa_gqa.py)
as an executable integration example.

### Sparse MHA

The shared page-sparse MHA path consumes block indices and per-request offsets
produced by a sparse selector. Sparse MHA computation starts during generation;
prefill attention computation remains dense. An algorithm can still compact
the retained KV cache after prefill to reduce cache size and later decode work.

| Parameter | Support |
|---|---|
| GPU architecture | SM100 and SM103 |
| Compute phase | Generation, including single-token and linear draft-token inputs |
| Attention type | MHA |
| Head counts | Positive and `num_q_heads == num_kv_heads`; no other discrete limit |
| Q heads per KV head | `1` |
| Head dimensions | Q/K/V: `64`, `80`, `128`, or `256` |
| Input dtype | BF16 or FP16 |
| Input layout | Fused QKV |
| Output dtype | Model dtype for head dimensions `64`, `80`, `128`, and `256`; E4M3 FP8 for head dimensions `64`, `128`, and `256` with an FP8 KV cache |
| KV-cache dtype | Model dtype for head dimensions `64`, `80`, `128`, and `256`; E4M3 FP8 for head dimensions `64`, `128`, and `256` |
| KV-cache layout | Paged KV cache; page size is a power of two and at least 8 tokens |
| Sparse granularity | Positive-size blocks expanded to KV-cache pages |
| Attention semantics | Causal self-attention |

The E4M3 entries above describe FP8 KV-cache and output paths. The fused model
QKV input remains BF16 or FP16; raw E4M3 fused QKV is not supported by the
page-sparse MHA path.

Backend developers can use
[`test_sparse_mha.py`](source:tests/unittest/_torch/attention/sparse/test_sparse_mha.py)
as an executable integration example.

<a id="block-sparse-mha-mqa-gqa"></a>

### Block-sparse MHA/MQA/GQA

The generic block-sparse path executes attention over KV blocks that a sparse
algorithm selects for each KV head. The algorithm hands its routes to the core
forward through the `block_sparse_attn_predict` hook as
`BlockSparseForwardInputs`: canonical BSR (`block_indptr` plus `block_indices`)
or a packed block bitmask, optionally with K/V block summaries so unselected
blocks contribute a proxy instead of being dropped. Only the block-sparse FMHA
library declares `supports_block_sparse_inputs`, so a request that carries
routes is never served by a dense kernel. Both the contiguous prefill path,
used by diffusion models that keep no KV cache, and the paged generation path
are provided by the vendored PrimTS kernels.

Both `k_summary` and `v_summary` are arithmetic means over the tokens present
in each KV block. A partial final block excludes padding from its mean. The
kernel weights each proxy by its represented token count; do not pass V sums
or pre-weight the summaries.

This is an attention capability, not a standalone public
`SparseAttentionConfig` algorithm. A user-facing algorithm must also provide
the selector, metadata, and backend integration.

| Parameter | Contiguous prefill | Paged generation |
|---|---|---|
| GPU architecture | SM100 and SM103 | SM100 and SM103 |
| Compute phase | Prefill with separate Q/K/V and no KV cache | Generation with a fixed per-request query length |
| Attention type | MHA, MQA, and GQA | MHA, MQA, and GQA |
| Head counts | Q heads must be divisible by KV heads; no other discrete limit | Q heads must be divisible by KV heads; no other discrete limit |
| Q heads per KV head | Any divisor of the Q head count | Any divisor of the Q head count |
| Head dimensions | Q/K/V: `128` | Q/K/V: `128` |
| Input dtype | BF16 or FP16 | BF16 or FP16 |
| Input layout | Separate Q `[tokens, q_heads, 128]` and K/V `[tokens, kv_heads, 128]` | Fused QKV |
| Output dtype | Model dtype | Model dtype |
| KV-cache dtype | No KV cache | Model dtype |
| KV-cache layout | No KV cache | Paged HND cache; page size `64` or `128` |
| Sparse granularity | Q blocks of `q_block_size` tokens by KV blocks of `8`, `16`, `32`, or a positive multiple of `64` tokens, selected per KV head | KV blocks of a positive multiple of `64` tokens, selected per KV head |
| Sparse routes | BSR or packed bitmask; optional K/V block summaries (proxy routes); optional packed `kv_valid_bits` for ragged KV tails | BSR; live per-request KV lengths and page tables |
| Attention semantics | Dense or causal self-attention; proxy routes require dense | Causal self-attention |

Routes are validated against the kernel's static profile on every call, and an
unsupported request raises instead of degrading to dense attention. A paged
request needs a page that holds at least one 64-token route fragment, which is
why page sizes below `64` are rejected.

Backend developers can use
[`test_prims_ts_block_sparse.py`](source:tests/unittest/_torch/attention/sparse/test_prims_ts_block_sparse.py)
as an executable integration example; it covers MHA, GQA, and MQA head
topologies, both model dtypes, KV block sizes `64` and `128`, page sizes `64`
and `128`, proxy routes, token-validity masks, and CUDA Graph replay.

<a id="framework-level-sparse-attention"></a>

## Supported Algorithms

The public `sparse_attention_config` API connects a sparse algorithm to its
selector, runtime metadata, cache management, and attention implementation.

| `algorithm` | Config class | Sparse mechanism | Attention implementation | Typical use |
|---|---|---|---|---|
| `rocket` | `RocketSparseAttentionConfig` | Prompt KV eviction, then page-level Top-K selection during decode | TRTLLM or Vanilla | Training-free sparsity for MHA/MQA/GQA models |
| `dsa` | `DeepSeekSparseAttentionConfig` | Learned token-level indexer followed by sparse MLA | TRTLLM | DeepSeek-V3.2 and compatible model-native DSA architectures |
| `deepseek_v4` | `DeepSeekV4SparseAttentionConfig` | Sliding-window attention plus compressed sparse or compressed dense history | TRTLLM | DeepSeek-V4 hybrid attention |
| `csa2` | `CSA2SparseAttentionConfig` | Sliding-window attention plus compressed history with shared KV/index sources | TRTLLM, with hardware-selected Flash helpers | DeepSeek-V4.1 |
| `minimax_m3` | `MiniMaxM3SparseAttentionConfig` | Learned block selection followed by sparse GQA | Dedicated Triton or packaged block-sparse implementation | MiniMax-M3 sparse layers |
| `skip_softmax` | `SkipSoftmaxAttentionConfig` | Dynamically skips eligible softmax work inside the FMHA kernel | TRTLLM | Existing full-attention models with calibrated or direct thresholds |

These configs are supported only by the PyTorch execution backend. The
"attention implementation" column refers to the attention kernel/backend used
inside that execution backend.

### Capability Comparison

| Capability | RocketKV | DSA | DeepSeek-V4 | CSA2 | MiniMax-M3 | Skip Softmax |
|---|---:|---:|---:|---:|---:|---:|
| Sparse prefill computation | No | Yes | Yes | Yes | Yes | Yes |
| Sparse decode computation | Yes | Yes | Yes | Yes | Yes | Yes |
| Reduces retained main KV history | Yes | No | Yes, through model-native compression | Yes, through model-native compression | No | No |
| Requires a model-trained selector | No | Yes | Yes | Yes | Yes | No |
| Selection granularity | Token eviction and pages | Tokens | Compressed entries | Compressed entries | Blocks | Kernel tiles |

"No" for RocketKV prefill means that prompt attention is still computed
densely. RocketKV selects which prompt KV entries to retain, so it reduces cache
size and later decode work.

### Algorithm Details

#### RocketKV

[RocketKV](https://arxiv.org/pdf/2502.14051) is a training-free, two-stage
algorithm for MHA, MQA, and GQA architectures. During prefill, it computes dense
attention and permanently evicts prompt KV entries beyond a prompt budget.
During decode, it scores retained pages and attends to the selected Top-K
pages.

RocketKV currently requires CUDA compute capability 10.0 or newer. KV-cache
block reuse and chunked prefill must be disabled. Speculative decoding,
disaggregated serving, KV-cache compression, and beam search are not supported.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import KvCacheConfig, RocketSparseAttentionConfig

llm = LLM(
    model="<path_or_hf_id>",
    sparse_attention_config=RocketSparseAttentionConfig(
        prompt_budget=2048,
        kt_cache_dtype="float8_e5m2",
    ),
    kv_cache_config=KvCacheConfig(enable_block_reuse=False),
    enable_chunked_prefill=False,
)
outputs = llm.generate(
    ["To be or not to be..."],
    SamplingParams(max_tokens=128),
)
```

```yaml
sparse_attention_config:
  algorithm: rocket
  prompt_budget: 2048
  kt_cache_dtype: float8_e5m2
kv_cache_config:
  enable_block_reuse: false
enable_chunked_prefill: false
```

The TRTLLM and Vanilla attention implementations support RocketKV. The
Vanilla implementation requires a BF16 KT cache.

RocketKV follows `kv_cache_config.use_kv_cache_manager_v2`. With the V2 KV
cache manager (the default), each KV cache block also stores the KT rows of its
request, so the KV cache memory budget covers the KT cache. Setting
`sleep_config` does not switch RocketKV to V1. The [V2 sleep/wake restrictions](sleep-wakeup.md)
apply. RocketKV also has these restrictions with V2:

- `kv_cache_config.enable_swa_scratch_reuse` must be disabled.
- Every attention layer must have the same number of KV heads and the same head
  size on each rank, and all layers must share one attention window.

#### DeepSeek Sparse Attention

DeepSeek Sparse Attention (DSA) is a model-native mechanism introduced by
DeepSeek V3.2. A learned MQA indexer scores the KV history, Top-K selects token
indices, and sparse MLA consumes them. Checkpoint fields define the indexer
head count, index head dimension, and Top-K; the safest configuration is to let
TensorRT LLM load them from the model.

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import DeepSeekSparseAttentionConfig

llm = LLM(
    model="deepseek-ai/DeepSeek-V3.2",
    sparse_attention_config=DeepSeekSparseAttentionConfig(),
)
```

On supported Blackwell and Rubin configurations, Guess-Verify-Refine (GVR) can replace the regular decode Top-K dispatcher. The current implementation accepts `index_topk` values `512`, `1024`, and `2048`, and indexer compression ratios `1` and `4`. Unsupported combinations fall back to the production insertion/radix Top-K path.

On Rubin (SM107), the self-sampling decode entry applies shape-based tuning for FP32, FP16, and BF16 logits. FP16/BF16 use the native Rubin router and decode wave with tuned register, sampling and launch options. Ordinary allocations use this global path without probing locality ownership or creating domain resources.

The model `TopK` module uses global GVR. To opt into domain execution, construct `PreparedRowTopK` from `tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_locality` with `co_local=True`. The default skips ownership queries. The logits producer, such as QK GEMM, must write complete padded rows into allocations owned by the corresponding domains. The prepared call verifies ownership, shape and resources before applying the full-batch plan to each domain's rows. Unknown ownership falls back to tuned global GVR. Inspect `mode` to see which path ran.

For multi-token decode, pass `next_n` to `PreparedRowTopK` (default 1). Each request has one uncompressed `kv_lens` entry and occupies `next_n` consecutive rows in both logits and output. If a domain boundary falls inside a request, the prepared call uses global GVR so every row retains its token position.

Use CUDA Graph replay for domain performance. Prepare and warm outside capture, retain the allocations and executor until graph destruction, then call `close()`. Automatic SM partitioning attempts BACKFILL when the remaining SMs can increase aligned budgets in the original proportions. Explicit SM budgets are honored. Callers own any executor they supply. If construction fails and the exception cause is `LocalityCleanupError`, call its `executor.close()` to retry outstanding releases. A failed synchronization during prepared-call cleanup can be retried with `close()`.

```yaml
sparse_attention_config:
  algorithm: dsa
  index_topk: 2048
  enable_heuristic_topk: true
```

See the
[DeepSeek V3/V3.2 example](source:examples/models/core/deepseek_v3/README.md)
for model precision, hardware, parallelism, MTP, chunked-prefill, cache-reuse,
and disaggregated-serving support.

On a disaggregated generation worker of a DSA model such as GLM-5.2, or of
DeepSeek-V4, `enable_kv_cache_offload: true` keeps the sparse KV history in
host memory and fetches the blocks each decode step selects into a bounded GPU
cache. Offload supports one-model MTP-Eagle drafting a linear chain with a fixed
draft length D (`decoding_type: MTP` without `use_mtp_vanilla` or
`use_dynamic_tree`): each step resolves the selections of its 1 + D query
tokens together on a single beam. By default, single-query decode retains two
selections and MTP retains one per query token. Set `gpu_cache_factor` to choose
how many selections each query token retains. For top-k `K`, an MTP generation
worker needs at least `(1 + D) * K` entries per request for potentially disjoint
selections, plus one entry per in-flight unit. A factor of 1 requests that
capacity, rounded up to whole pages. A smaller positive factor can work if page
rounding still provides enough entries. Startup rejects a cache below this
minimum. Increase the factor if the requested cache is too small. If the device
limit is below the minimum, reduce the draft length. Single-query decode
requires a factor of at least 1.
Offload rejects Eagle3, vanilla MTP, dynamic trees, a variable draft length
(`draft_len_schedule` or the acceptance-rate fallback), pipeline parallelism,
and speculative decoding with MiniMax-M3.

With MTP and sparse KV offload, the generation worker warms up the configured
decode shapes using a temporary cache. It accounts for activation and CUDA graph
memory before applying `free_gpu_memory_fraction` and captures the serving
graphs again with the final cache. The capacity report gives the number of
requests whose histories fit at the reported sequence length. Shorter requests
can use larger graph batches.

#### DeepSeek-V4 Hybrid Sparse Attention

For generation-worker offload and MTP constraints, see the [KV cache offload section](#deepseek-sparse-attention).

DeepSeek-V4 interleaves three model-native attention modes:

- sliding-window attention over recent raw tokens;
- compressed sparse attention over 4x-compressed history selected by an
  indexer;
- compressed dense attention over 128x-compressed history.

TensorRT LLM normally constructs `DeepSeekV4SparseAttentionConfig` from the
checkpoint. An explicit config overrides matching fields; it must preserve the
model's attention layout. The current implementation requires
`window_size=128`, compression ratios from `{1, 4, 128}`, Hopper (`SM90`) or
Blackwell (`SM100+`) GPUs, KV-cache blocks of `128` or `256` tokens, and beam
width `1`. Hopper requires `kv_cache_config.dtype=fp8_ds_mla`; on SM120 and
SM121, that cache layout requires 256-token blocks.

```yaml
sparse_attention_config:
  algorithm: deepseek_v4
  window_size: 128
  index_topk: 512
```

See the
[DeepSeek-V4 example](source:examples/models/core/deepseek_v4/README.md) for
checkpoint-derived configuration and deployment constraints.

#### DeepSeek-V4.1 CSA2

DeepSeek-V4.1 selects `CSA2SparseAttentionConfig` from its checkpoint. Keep
checkpoint compression ratios, KV/index source ownership, window and Top-K
geometry intact; CSA2 is model-native rather than a switch for arbitrary MLA models.

CSA2 automatically checks for page changes on the CPU during steady decode.
It uses NumPy when the native check is unavailable or the inputs are unsupported.

```yaml
sparse_attention_config:
  algorithm: csa2
```

| Constraint | CSA2 support |
|---|---|
| Hardware | SM100 family: PrimTS on SM100/103/107 with `dtype: fp8`, native trtllm-gen otherwise (see the KV-cache dtypes below). SM90 (FlashMLA BF16) and SM120/121 (FlashInfer BF16 FA2) only for checkpoints without candidate-consumer layers |
| Attention shape | One KV head, 512-dimensional queries/values, 448 non-RoPE and 64 RoPE channels; checkpoint-defined Q heads |
| Compression | Ratios `0` (SWA only), `1`, `2`; checkpoint-defined shared KV/index sources |
| KV-cache block size | `128` or `256` tokens |
| Persistent cache | SWA records selected by `dtype` (see the KV-cache dtypes below); NVFP4 main/index records |
| Staging | BF16; FP8 on native trtllm-gen without packed attention via `dtype: fp8` or `fp8_ds_mla` |
| Parallelism | TP/EP and attention DP; PP/CP and disabled-layer masks unsupported |
| Runtime | Chunked prefill, prefix reuse, overlap and CUDA graphs; embedded DSpark linear verification; tree verification and `kv_cache_config.enable_kv_pool_rebalance` unsupported |

`kv_cache_config.dtype` selects the persistent SWA record and, unless
`TRTLLM_CSA2_COMPUTE_BACKEND` names a provider, the attention provider on
SM100/103/107. `fp8` and `fp8_ds_mla` are different formats:

| `kv_cache_config.dtype` | Persistent SWA row (512 channels) | Default provider on SM100/103/107 | Native trtllm-gen generation |
|---|---|---|---|
| `fp8` | 512 E4M3 bytes at one process-wide power-of-two scale: unit by default, saturating at ±448; `TRTLLM_CSA2_SWA_FP8_AMAX` names the largest magnitude to hold | PrimTS | Stages every generation step |
| `fp8_ds_mla` | 528 bytes: 512 E4M3 bytes and 16 UE8M0 scales, one per 32 channels | Native trtllm-gen | Fused decode (64 query heads) and direct decode read the packed caches |
| `auto`, `bfloat16` | 528 bytes, as for `fp8_ds_mla` | Native trtllm-gen | Fused decode (64 query heads); other tiles stage in BF16 |

To serve DeepSeek-V4.1 on the native provider with per-group SWA scales, use
`dtype: fp8_ds_mla`. `TRTLLM_CSA2_COMPUTE_BACKEND=trtllm` or `prims_ts` overrides
the default provider for any dtype; PrimTS reads both SWA records. Context and
generation instances of a disaggregated deployment must use the same dtype, and with
`fp8` the same `TRTLLM_CSA2_SWA_FP8_AMAX` storage scale: a peer whose SWA records differ
is rejected when it registers.

CSA2 context preparation uses the main Python bindings to pack shared KV staging
offsets and scan mapped page-table bounds on the CPU. Small shared plans are
packed in Python. Packing and page scanning fall back independently when their
native helper is unavailable or declines the input.

Candidate-consumer layers (index-source layers after the checkpoint's
`candidate_source_layer_id`; the released checkpoint has them) score their
candidates with DeepGEMM sparse MQA logits. A checkpoint with such layers needs
an SM100-family GPU, a DeepGEMM build with those kernels, 32 index heads of 128
dimensions and a `candidate_block_size` that is a multiple of 8; otherwise model
construction fails with an error that names the missing requirement.

Decoder bounded replay is an **approximation enabled by default** for eligible
CED layouts. It computes a trailing Decoder window while the Encoder produces
the complete GLOBAL history. Set `TRTLLM_V41_DECODER_BOUNDED_REPLAY=0` before
starting workers to use full Decoder prefill. The replay window is 140 tokens,
or one more than the required SWA window (including an embedded DSpark capture
window) when that is larger; `TRTLLM_V41_BOUNDED_REPLAY_TOKENS` overrides it and
must exceed the required window. Encoder replay is also enabled by default when
Decoder bounded replay runs with CED precompute, as on the released checkpoint:
prefix reuse can then evict OPTIONAL Encoder SWA state and recover it by
approximate bounded replay over the same window. Set
`TRTLLM_V41_ENCODER_REPLAY=0` to keep REQUIRED Encoder state instead. Without
CED precompute, or when `max_num_tokens` does not exceed the replay window,
Encoder state stays REQUIRED; an explicit `TRTLLM_V41_ENCODER_REPLAY=1` then
fails model construction in the first case and is ignored with a warning in the
second. When Encoder replay and prefix block reuse are enabled, its window must also be at least
`kv_cache_config.tokens_per_block`; smaller combinations are rejected during
cache initialization and sizing. With 256-token blocks, set
`TRTLLM_V41_BOUNDED_REPLAY_TOKENS` to at least 256. Set these consistently for
all workers. Replay eligibility and output
requirements can retain full prefill, as described in the [CSA2 implementation guide](../../../tensorrt_llm/_torch/attention/backends/sparse/csa2/README.md).

Validate task accuracy against full prefill on the intended checkpoint before
deploying bounded replay or optional packed/approximate selector paths. Include
fresh prompts, reused prefixes, chunk boundaries and speculative verification;
component tests of cache bytes and graph replay do not establish whole-model
accuracy or end-to-end disaggregated-serving support.

##### ModelingV2 targets on GB300

On SM103 (GB300), DeepSeek-V4.1-Flash-NVFP4 checkpoints (NVFP4 routed experts,
FP8 or MXFP4 Engram tables) are served by default by the ModelingV2 targets of
`tensorrt_llm/_torch/modeling_v2/models/deepseek_v41` instead of the built-in
model, at three parallel layouts:

| Target | Layout |
|---|---|
| `flash_nvfp4__sm_103__dep2` | 2 ranks, attention DP, MoE EP2 (the context role; no speculative decoding) |
| `flash_nvfp4__sm_103__dep` | 8 or 32 ranks, attention DP, MoE EP over every rank; DSpark or no speculation |
| `flash_nvfp4__sm_103__tep8_moe_tp4_ep2` | 8 ranks, tensor-parallel attention, MoE TP4 x EP2; DSpark or no speculation |

They need an FP8 KV cache of 528-byte scaled SWA records
(`kv_cache_config.dtype: fp8_ds_mla`) with 128-token blocks,
and a checkpoint with a vision tower only with `disable_mm_encoder: true`
(image requests are then refused). A deployment with a setting a target does
not implement runs the built-in model instead, with a log line naming the
setting: other MoE backends (each target runs AUTO and the backend it
implements: CUTEDSL for `dep2`, TRTLLM or MEGAMOE_CUTEDSL for `dep`, TRTLLM
for `tep8_moe_tp4_ep2`), expert load balancers other than MegaMoE's static and
warmup placement, low-precision MoE combine where a target combines in bf16,
the CSA2 options `use_fp8_staging: false`, `use_cute_dsl_paged_mqa_logits`,
`use_gvr_emission` and the temporal-hint GVR engine, `FORCE_DETERMINISTIC`,
LoRA, `torch_compile_config`, piecewise prefill CUDA graphs, dummy weights, the
Ray orchestrator, `bounded_replay_on_generation`, and more than 13 DSpark
drafts per step. The full list is `limits.py` of that family.

Set `modeling_v2: off` to serve these layouts with the built-in model, or
`modeling_v2: require` to fail instead of falling back.

#### MiniMax-M3 Block-Sparse GQA

MiniMax-M3 uses model-native block-sparse GQA in its sparse layers. An index
branch scores main KV-cache blocks, forces configured initial/local blocks into
the selection, and chooses the remaining Top-K blocks before sparse GQA.
Defaults such as four index heads, index dimension `128`, block size `128`, and
16 selected blocks come from the checkpoint-compatible config.

```yaml
sparse_attention_config:
  algorithm: minimax_m3
```

Two implementations are available:

- `triton` is the legacy reference implementation and remains the configuration
  default. Selecting it logs a recommendation to use `msa`. It does not support
  NVFP4 KV cache.
- `msa` is the recommended implementation and requires an SM100-family GPU (SM100 or
  SM103), the `fmha_sm100` package, and `sparse_block_size=128`.

```yaml
sparse_attention_config:
  algorithm: minimax_m3
  implementation: msa
```

For NVFP4 KV cache, select MSA explicitly:

```yaml
kv_cache_config:
  dtype: nvfp4
  enable_block_reuse: false
sparse_attention_config:
  algorithm: minimax_m3
  implementation: msa
  indexer_kv_dtype: fp8
```

With NVFP4 KV cache, sparse target layers use packed E2M1 data and FP8 block
scales. Dense target layers and the shared Eagle3 draft layer keep FP8 caches.
Prefill uses MSA kernels; decode uses TensorRT LLM's Triton sparse kernels
within the MSA backend. This does not select `implementation: triton`.
The optional `fuse_qkv_index_projection: true` supports FP8 and NVFP4 main
caches with an FP8 indexer, with or without `enable_kv_cache_offload: true`.
The MiniMax-M3.1-Flash targets of the Modeling V2 `minimax_m3`
family also accept a standalone DSpark drafter; see the deployment guide.

On a disaggregated generation worker, `enable_kv_cache_offload: true` keeps
sparse main K/V history and its NVFP4 block scales in host memory. Decode
fetches the union of the blocks selected by the local KV heads into a bounded
GPU cache; each head still attends to its original selection. Dense attention
layers and index keys remain resident. The growing 128-token block is restored
before appending a token and written back after the step, including when a
transferred prompt ends inside a block.

```yaml
# Generation worker of a disaggregated deployment.
cache_transceiver_config:
  backend: NIXL
kv_cache_config:
  dtype: nvfp4  # fp8 is also supported
  tokens_per_block: 128
  use_kv_cache_manager_v2: true
  enable_block_reuse: true  # text-only deployments; see below
sparse_attention_config:
  algorithm: minimax_m3
  implementation: msa
  indexer_kv_dtype: fp8
  enable_kv_cache_offload: true
  kv_cache_offload_config:
    gpu_cache_factor: 6.0
```

Enable offload only on the generation worker and use matching KV precision
on the context worker. An offloading worker serves only generation requests, so
it requires a `cache_transceiver_config`. MiniMax-M3 offload requires
single-token, single-beam generation, pipeline parallel size 1, and no
speculative decoding.
`gpu_cache_factor` multiplies the maximum union size (`sparse_topk_blocks`, which
MSA fixes at 16, times local KV heads), with one additional block reserved for
writing. A larger factor
holds more of each request's recently selected blocks on the GPU, so fewer
decode steps wait for host fetches, at the cost of GPU memory per request. In a
32K-input decode benchmark on two GB300 GPUs, a factor of 6 reached a 95.5%
sparse cache hit rate and decoded faster than the default 2.0, which reached
86.4%. `host_history_size` optionally bounds the host history budget in bytes;
when unset, sizing follows the shared sparse offload memory planner. CUDA graphs
reuse the same arena and page-table allocations across batch changes.

KV cache manager V2 supports reuse of received prompt blocks on MSA generation
workers, including with offload enabled, for text-only deployments. The
`trtllm-serve` handoff from the context worker to the generation worker does not
carry the hashes of image and video inputs, so a generation worker cannot
distinguish prompts whose token IDs match but whose images or videos differ.
When the deployment serves image or video inputs, keep `enable_block_reuse: false`
on the generation worker. Repeated prompts reuse sparse K/V and
NVFP4 scales from host pages together with the resident dense K/V and index
keys. The KV transfer skips reused full blocks and transfers the remaining
suffix, including any partial block. Offloaded generation history is not
published to the reuse tree. A resident generation worker publishes its
generated blocks too unless `block_reuse_config.policy` is `per_request`, which
gives it the same limit, for example to compare the two modes. The validated
configuration keeps `enable_block_reuse: false` on the context worker.
`FORCE_DETERMINISTIC=1` disables block reuse; leave it unset or set it to `0`
when enabling reuse.

The sparse path has no dense fallback.
Eagle3 supports one shared draft layer and linear drafting; other MTP/tree
configurations are unsupported. NVFP4 KV with piecewise CUDA graphs is not
qualified by the existing FP8-KV PCG tests. See the
[MiniMax-M3 deployment guide](../deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md)
for supported checkpoints and parallel deployment settings.

<a id="kernel-level-sparse-attention"></a>

#### Skip Softmax Attention

Skip Softmax Attention, also known as BLASST, dynamically skips eligible work
inside a FlashAttention-style kernel. It does not select tokens, alter the
model architecture, or reduce KV-cache storage.

The kernel consumes `threshold_scale_factor` and combines it with sequence
length at runtime. You can provide that value directly:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import SkipSoftmaxAttentionConfig

llm = LLM(
    model="<path_or_hf_id>",
    sparse_attention_config=SkipSoftmaxAttentionConfig(
        threshold_scale_factor={"prefill": 1000.0, "decode": 500.0},
    ),
)
```

```yaml
sparse_attention_config:
  algorithm: skip_softmax
  threshold_scale_factor:
    prefill: 1000.0
    decode: 500.0
```

Alternatively, provide `target_sparsity`. This path requires the checkpoint to
contain a calibration formula that maps the requested target to the kernel's
threshold scale factor. `target_sparsity` is calibration guidance rather than a
runtime guarantee; the achieved sparsity depends on the model inputs and
workload.

```yaml
sparse_attention_config:
  algorithm: skip_softmax
  target_sparsity:
    prefill: 0.5
    decode: 0.3
```

Both fields accept a scalar for both phases or a dictionary with `prefill` and
`decode` values. If both are present, `threshold_scale_factor` takes
precedence. User-provided `target_sparsity` overrides a checkpoint default.

Model Optimizer can store calibration metadata in the checkpoint's
`config.json`:

```json
{
  "sparse_attention_config": {
    "config_groups": {
      "group_0": {
        "algorithm": "skip_softmax",
        "threshold_scale_factor": {
          "formula": "a * exp(b * target_sparsity)",
          "prefill": {"a": 100.0, "b": 5.0},
          "decode": {"a": 0.05, "b": 10.0}
        },
        "target_sparsity": {"prefill": 0.5, "decode": 0.3},
        "ignore": ["model.layers.0.self_attn"]
      }
    }
  }
}
```

The formula is a [numexpr](https://numexpr.readthedocs.io/) expression over
`target_sparsity` and named coefficients. The optional `ignore` list uses
fnmatch layer patterns. At most one checkpoint config group may use the
`skip_softmax` algorithm.

TRT-LLM imports NumExpr only when it needs to consume a checkpoint formula.
During package bootstrap, TRT-LLM defaults `NUMEXPR_NUM_THREADS` to `1` without
overriding an explicit environment setting. This evaluates the scalar formulas
without creating a NumExpr worker pool while allowing applications with
substantial NumExpr work to opt into parallel evaluation. This setting controls
only NumExpr and does not replace workload-specific OpenMP tuning. Applications
that import NumExpr before TRT-LLM must configure it before process startup.

On Rubin (SM107), set `uses_spcompress` to use 2:4 activation sparsity in the
context phase. For each query, the kernel keeps the two largest of every four
attention scores along the keys, then applies softmax. This changes the model
output, so measure accuracy before you deploy it. The option is off by default
and is independent of the skip-softmax threshold:

```yaml
sparse_attention_config:
  algorithm: skip_softmax
  threshold_scale_factor: 0
  uses_spcompress: true
```

Limits of `uses_spcompress`:

- It applies to SM107 only. Other GPUs ignore it and log a warning.
- It applies to the context phase only, and the context phase must run FP8
  attention.
- With KV cache reuse or chunked prefill, models without MLA need an FP8 KV cache,
  `tokens_per_block=32`, and a head size of 64, 128, 256 or 512. Head size 512 does
  not support sliding-window attention.
- Models with MLA need 192-dimension Q and K, and 128-dimension V.

With KV cache reuse or chunked prefill, TensorRT LLM raises an error if no 2:4 kernel
exists for the configuration. Head size 72 is an exception: it runs a dense kernel,
and the option has no effect.

Skip Softmax Attention requires the TRTLLM attention backend. Other attention
backends do not apply it.

## Usage with trtllm-bench and trtllm-serve

Sparse attention is configured through `sparse_attention_config` on the
PyTorch backend. DeepSeek-V3.2 provides a mature end-to-end example: its
checkpoint defines the DSA indexer geometry and Top-K, so the minimal YAML only
needs to select the `dsa` algorithm.

```yaml
# config.yml
sparse_attention_config:
  algorithm: dsa
```

Start an OpenAI-compatible server with the same config file used for other
PyTorch backend options:

```bash
trtllm-serve deepseek-ai/DeepSeek-V3.2 \
  --backend pytorch \
  --tp_size 8 \
  --ep_size 8 \
  --custom_tokenizer deepseek_v32 \
  --config ./config.yml
```

For a throughput benchmark, first prepare or supply a tokenized dataset, then
pass the same config to `trtllm-bench`:

```bash
trtllm-bench --model deepseek-ai/DeepSeek-V3.2 \
  prepare-dataset \
  --output ./deepseek-v3.2-dataset.json \
  token-norm-dist \
  --input-mean 4096 \
  --output-mean 512 \
  --input-stdev 0 \
  --output-stdev 0 \
  --num-requests 16

trtllm-bench --model deepseek-ai/DeepSeek-V3.2 throughput \
  --backend pytorch \
  --tp 8 \
  --ep 8 \
  --dataset ./deepseek-v3.2-dataset.json \
  --max_batch_size 16 \
  --max_num_tokens 8192 \
  --config ./config.yml
```

Use a local checkpoint path in place of the Hugging Face model ID when needed.
Other sparse algorithms use the same YAML entry point with their own
`algorithm` discriminator and settings. See the
[DeepSeek V3/V3.2 example](source:examples/models/core/deepseek_v3/README.md)
for model precision, hardware, parallelism, MTP, chunked-prefill, cache-reuse,
and disaggregated-serving configurations.

## Further Reading

- [KV Cache Compression](kv-cache-compression.md) — methods that reduce the
  stored KV representation or retained KV set outside the Attention kernel.
- [Blog 17: Sparse Attention in TensorRT-LLM](../blogs/tech_blog/blog17_Sparse_Attention_in_TensorRT-LLM.md) — framework design, per-algorithm implementation details, evaluation results.
- [Blog 16: Accelerating Long Context Inference with Skip Softmax Attention](../blogs/tech_blog/blog16_Accelerating_Long_Context_Inference_with_Skip_Softmax_Attention.md) — algorithm details, kernel internals, end-to-end benchmarks.
- [Sparse Attention Development Guide](../developer-guide/sparse-attention-development-guide.md) — how to add a new sparse attention algorithm, including config classes, prediction modules, auxiliary memory, and registration.

# Sampling

The PyTorch backend supports a wide variety of features, listed below:

| Forward Pass       | Sampling Strategies              | Sampling Features              |
|--------------------|----------------------------------|--------------------------------|
| No drafting        |  Greedy                          | Guided Decoding                |
| Draft target model |  TopP                            | Plugging Logits Post-Processor |
| Eagle 3            |  TopK                            | Temperature                    |
| Ngram              |  TopK + TopP                     | MinP                           |
|                    |  Beam Search                     | Embedding / Logits Bias        |
|                    |  Best of / n (composable)        | Stop criteria                  |
|                    |  Rejection sampling (composable) | Return Logits                  |
|                    |                                  | Return LogProbs                |
|                    |                                  | TopK LogProbs                  |
|                    |                                  | Penalties                      |

## General usage

TorchSampler is the only sampler; the `sampler_type` argument and the TRTLLM Sampler it selected have been removed. `sampler_type="auto"` and `sampler_type="TorchSampler"` are still accepted and ignored, while `sampler_type="TRTLLMSampler"` is rejected. When migrating off TRTLLM Sampler, also review the settings tuned for it, notably `logprobs`: under TorchSampler, `logprobs=0` returns the sampled token's log probability.

Here is an example to run a model with basic usage of sampling parameters. This example prepares two identical prompts which will give different results due to the sampling parameters chosen:

```python
from tensorrt_llm import LLM, SamplingParams
llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')
sampling_params = SamplingParams(
        temperature=1.0,
        top_k=8,
        top_p=0.5,
    )
llm.generate(["Hello, my name is",
            "Hello, my name is"], sampling_params)
```

It is also possible to specify different sampling parameters on a per-prompt basis:

```python
from tensorrt_llm import LLM, SamplingParams
llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')
sampling_params_0 = SamplingParams(
        temperature=1.0,
        top_k=8,
        top_p=0.5,
    )
sampling_params_1 = SamplingParams(
        top_k=4,
    )
llm.generate(["Hello, my name is",
            "Hello, my name is"],
            [sampling_params_0,
            sampling_params_1])
```

### Model generation config defaults

The PyTorch backend can use compatible sampling defaults explicitly specified
in a model's `generation_config.json`. This behavior is opt-in:

```python
from tensorrt_llm import LLM

llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8',
          generation_config='auto')
```

For `trtllm-serve`, enable it on the command line:

```bash
trtllm-serve nvidia/Llama-3.1-8B-Instruct-FP8 --generation-config auto
```

or in the server YAML configuration:

```yaml
generation_config: auto
```

The `generation_config` option has two modes:

* `trtllm` (default) keeps the TRT-LLM sampling behavior and defaults.
* `auto` loads supported sampling values from the model's
  `generation_config.json`.

In `auto` mode, values are resolved in this order:

1. A value explicitly specified by the request.
2. A value explicitly present in `generation_config.json`.
3. The existing default for the LLM API or serving protocol.

The supported fields are `temperature`, `top_p`, `top_k`, `min_p`,
`repetition_penalty`, `no_repeat_ngram_size`, `length_penalty`, and
`early_stopping` when its value is a boolean or integer. Defaults synthesized
by Hugging Face Transformers for fields absent from the JSON file are not
applied.

TRT-LLM's existing model-specific handling of `eos_token_id`, BART
`forced_bos_token_id`, and Whisper suppression tokens remains active in both
modes.

### LLM API sampling behavior when using Torch Sampler

* The sampling is controlled via `SamplingParams`.

* By default (`temperature = top_p = top_k = None`), greedy sampling is used
  (unless min-p or top-p decay is active, see below). With
  `generation_config='auto'`, values explicitly specified in the model's
  `generation_config.json` take the place of these defaults; see
  [Model generation config defaults](#model-generation-config-defaults).

* If either `temperature = 0`, `top_p = 0`, `top_k = 1`, and/or `min_p = 1`, is specified,
  sampling is greedy, irrespective of the values of the remaining parameters.

* Otherwise, sampling proceeds according to the specified sampling parameter values and any
  unspecified parameters default to `top_k = 0`, `top_p = 1`, `min_p = 0`, `temperature = 1.0`:

  * The logits are scaled by `1/temperature` before applying softmax to compute probabilities.
    Sampling is performed according to these probabilities.

  * If `top_k = 0` (or `top_k = vocab_size`), `top_p = 1` and `min_p = 0`, the output tokens
    are sampled from the entire vocabulary.

  * If `0 < min_p < 1` is specified, the sampling is restricted to the tokens whose probability
    is at least `min_p` times the probability of the most likely token ("min-p sampling").
    When combined with `top_k` and/or `top_p`, `min_p` is applied first.

  * If `1 < top_k < vocab_size` is specified, the sampling is restricted to
    the `top_k` highest-probability tokens.

  * If `0 < top_p < 1.0` is specified, the sampling is further restricted to a minimal subset
    of highest-probability tokens with total probability greater than `top_p` ("nucleus sampling").
    In particular, the probability of the lowest-probability token in the selected
    subset is greater or equal than the probability of any not selected token.
    When combined with `top_k`, the probabilities of the tokens selected by `top_k` are rescaled
    such that they sum to one before `top_p` is applied.

  * The implementation does not guarantee any particular treatment of tied probabilities.

* Top-P decay is supported: if `top_p_decay < 1` is specified, the effective `top_p` is
  multiplied by `top_p_decay` after every sampled token, bounded from below by `top_p_min`
  (default `1e-6`), and reset to the initial `top_p` whenever the token `top_p_reset_ids`
  is sampled (default `-1`, which never matches a token). Out-of-range values
  (`top_p_decay` or `top_p_min` outside `(0, 1]`, negative `top_p_reset_ids`) are rejected.

  * An active top-p decay implies top-p sampling even if `top_p` is unspecified or `top_p = 1`
    (the initial `top_p` then defaults to 1). However, explicitly requested greedy sampling
    (`temperature = 0`, `top_p = 0`, and/or `top_k = 1`) takes precedence over top-p decay.

  * Top-P decay is not supported in combination with beam search or with speculative decoding
    modes that route draft tokens through the Torch Sampler; such requests are rejected.

* Positive Min-P is supported with one-model speculative decoding under the default
  `advanced_sampling_mode: full`; the `no_*` specializations reject such requests at
  admission (see [Advanced sampling mode](#advanced-sampling-mode-speculative-decoding)).

* Occurrence penalties are supported: `repetition_penalty`, `presence_penalty` and
  `frequency_penalty` discourage (or encourage) the model from reusing tokens it has
  already seen. All three rewrite the logits before temperature scaling. They are driven
  by the occurrence history of the prompt plus everything generated so far, with one
  exception under Helix context parallelism, below. Writing `c` for the
  number of times a token has occurred in that history:

  * `repetition_penalty` (default `1.0`) rescales the logit of every token with `c > 0`:
    the logit is divided by the penalty when it is non-negative and multiplied by it when
    it is negative. The two branches move a positive and a negative logit the same way, so
    a value `> 1` always pushes a seen token down, and a value `< 1` always pulls it up.
    Must be `> 0`.

  * `presence_penalty` (default `0.0`) subtracts the penalty itself from every token with
    `c > 0`. The amount does not depend on `c`, so it controls whether a token reappears,
    not how often.

  * `frequency_penalty` (default `0.0`) subtracts the penalty multiplied by `c`, so the
    more often a token has already been produced, the harder it is pushed down.

  * `prompt_ignore_length` (default `0`) excludes the first N prompt tokens from the
    presence and frequency counts. Those ignored tokens still count for
    `repetition_penalty`. Values `<= 0` have no effect, and values larger than the prompt
    are clamped to the prompt length.

  * With beam search the occurrence history is kept per beam rather than per request:
    each beam is penalized against the tokens on its own path, and whenever a beam
    continues another one it inherits that beam's history. The prompt seeds every beam
    alike, so `prompt_ignore_length` applies to all of them equally.

  * With one-model speculative decoding the penalties must be enabled at deploy time
    with `enable_penalty: true` in the speculative decoding config, because they need
    an occurrence workspace that is allocated up front. While the flag is off, a
    request that sets any of the three to a non-neutral value is rejected at admission
    rather than decoded without them. Dynamic trees (except EAGLE 3 with `dynamic_tree_max_topK: 1`), relaxed
    acceptance for thinking and standalone suffix automaton are not supported. Such requests are
    rejected even when the flag is on. Only the
    target distribution is penalized; the draft model proposes from its unpenalized
    distribution, which leaves the sampled result unchanged but can lower the
    acceptance rate as the penalty grows. The exception: on a disaggregated generation
    server with Helix context parallelism, each rank holds only its slice of the prompt.
    Its history therefore holds only the tokens generated after the prompt. A penalized
    request can then produce different tokens there than without Helix.

* An embedding bias (`embedding_bias`, or `logit_bias` of `/v1/completions` and
  `/v1/chat/completions`) is added to the logits before the penalties. Bad words (`bad`,
  `bad_token_ids`) are excluded from sampling after them. A single-token bad word is always
  excluded. A longer one is excluded when the sequence (prompt included) ends with all of
  its tokens but the last. A request with a bias value
  that is not finite in float32 (beyond about 3.4e38 in magnitude) is rejected at admission.
  Over HTTP, each `logit_bias` value must also be within [-100, 100]. `/v1/responses` ignores
  `logit_bias` and the occurrence penalties.

  * With one-model speculative decoding both must be enabled at deploy time with
    `enable_penalty: true` in the speculative decoding config, the flag that also enables
    the occurrence penalties; while it is off, a request that sets either is rejected at
    admission. A request may bias at most 1024 tokens and carry at most 256 bad words of
    at most 16 tokens each; a request beyond these limits is rejected at admission.
    Dynamic trees (except EAGLE 3 with `dynamic_tree_max_topK: 1`), relaxed acceptance for
    thinking and standalone SA are not supported. Such requests are rejected even when the flag is on. Both
    exact-match verification and rejection sampling verify against the edited target
    distribution, so the sampled result is the one of non-speculative decoding. The
    draft model proposes from its unedited distribution, which can lower the acceptance
    rate: a draft token that is a bad word is never accepted. On a disaggregated generation
    server with Helix context parallelism, each rank matches a multi-token bad word against
    its own slice of the prompt. The ranks can then disagree on a word that starts in the
    prompt.

* If `no_repeat_ngram_size = n` is specified, any token that would recreate an `n`-gram already
  present in the sequence (prompt included) is excluded from sampling. `None` or `0` disables
  the restriction.

### Performance

The Torch Sampler samples every non-greedy strategy (temperature, top-k, top-p, min-p and their
combinations) with one fused kernel, which applies all the filters in a single launch and takes
the sampling parameters and the random seed and offset per row. A seeded request's random stream
therefore depends only on its own seed, prompt length and draws so far, not on where it sits in
the batch. With one sampled token per step (no speculative decoding), a token's offset is its
sequence position, prompt included, so a request whose prompt is an earlier request's prompt plus
the first tokens it generated, with the same seed, draws the same random numbers at each position
as the earlier request did. The sampled tokens can still differ across batch sizes, because the
kernel picks its algorithm by the number of rows. The kernel computes the complete set of token
sampling probabilities (after top-k / top-p masking etc.) only when the user requests them.

Moreover, Torch Sampler internally batches requests with compatible sampling parameters. This
can greatly reduce the overall latency of the sampling step when request batches are comprised
of requests with very heterogeneous sampling strategies (e.g. a mix of requests using greedy and top-p-after-top-k sampling).

## Advanced sampling mode (speculative decoding)

For one-model speculative decoding (e.g. MTP-Eagle one-model), the per-request
advanced sampler applies a `top_k` mask, a temperature softmax, and a `top_p`
filter before sampling each draft/target token. When a deployment fixes its
sampling configuration such that a filter is always disabled (`top_k = 0` /
`top_k = vocab_size`, or `top_p = 1`), that filter's kernel is pure overhead.

`advanced_sampling_mode` (on `DecodingBaseConfig`, so it is available to any
speculative config) lets you skip those redundant kernels for a fixed deploy
config. The output is identical to `FULL` whenever the skipped filter is already
disabled (except for the seeded draws noted below), so this is a lossless
throughput optimization for advanced use cases:

| Mode | `top_k` kernel | `top_p` kernel | `min_p` kernel |
|---|---|---|---|
| `full` (default) | applied | applied | applied |
| `no_topk` | **skipped** | applied | **rejected** |
| `no_topp` | applied | **skipped** | **rejected** |
| `no_topk_no_topp` | **skipped** | **skipped** | **rejected** |

`full` applies all three in one fused kernel, which is why it is the only mode that takes
`min_p`; the others have no `min_p` input, so such a request is **rejected at admission**
rather than skipped like a disabled `top_k` or `top_p`. That kernel also skips a filter a
request left at its neutral value, so the `no_*` modes save work only for requests that
wanted the filter anyway.

Notes:

* `full` is the default and always safe; the specialization is opt-in.
* `advanced_sampling_mode` and `use_rejection_sampling` are independent: every mode
  works with rejection sampling on or off; the flag no longer gates the mode choice.
* `no_topp` and `no_topk_no_topp` disable `top_p`, switching the sampler from the
  fused `top_p_sampling_from_probs` to the cheaper `sampling_from_probs`; `no_topk`
  keeps `top_p`.
* Greedy requests (temperature at or below the greedy threshold) can be batched with
  sampled requests in any mode. In `full` the fused sampler returns their exact argmax
  (the lowest token id on a tie), whatever else is in the batch. `no_topk`, `no_topp`
  and `no_topk_no_topp` sample through FlashInfer at a sentinel temperature, which can
  pick either of two exactly tied logits, so a greedy request can differ from a plain
  greedy run. Use `full` when greedy outputs must be reproducible.
* `advanced_sampling_mode` is a deploy-time choice; it is *not* part of the CUDA
  graph key, so it adds no extra warmup graphs.
* Seeded draws of DFlash/DSpark: a one-model DFlash/DSpark deployment with
  `no_topk_no_topp`, `use_rejection_sampling=False` and a vocab-sharded TP target
  LM head (plain TP, no attention DP) samples its temperature-only target tokens
  on each rank's vocab shard (Gumbel-max, without gathering the logits). They
  follow the same distribution as with `FULL` (up to a tail below ~4e-9
  probability that is never drawn), but from a different random stream: a seeded
  request need not reproduce the token sequence it gets with `FULL`.

```python
from tensorrt_llm.llmapi import MTPDecodingConfig

spec_config = MTPDecodingConfig(
    max_draft_len=3,
    advanced_sampling_mode="no_topk_no_topp",  # temperature-only deploy config
)
```

### Get per-token logprob of the target model

Post-training and similar workloads need the target model's logprob of each token that one-model speculative decoding
(MTP, Eagle3, DraftTarget, DFlash, DSpark) generates. Only the simple logprob format is supported
(`logprobs_simple_format=True`), which is a flat list of floats: the target model's logprob of each generated token.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import MTPDecodingConfig

llm = LLM("<model>", speculative_config=MTPDecodingConfig(max_draft_len=3))
params = SamplingParams(
    temperature=0.8,
    logprobs=0,                  # the sampled token only
    logprobs_simple_format=True,  # a flat list of floats
    # logprobs_mode="processed",  # default "raw"; "processed" applies the temperature
)
output = llm.generate("Hello", params).outputs[0]
print(output.logprobs)  # [-0.12, -1.93, ...], one float per generated token
```

Supported:

* the sampled token's logprob, one `float` per generated token
* `logprobs_mode`: `"raw"` (default) or `"processed"` (the logits divided by the request temperature, with
  temperature-only sampling)
* CUDA graphs, tensor parallelism, attention DP, rejection sampling and disaggregated serving
  (context-first only: the first token's logprob travels in `DisaggregatedParams.first_gen_log_probs`; a
  `generation_first` request with logprobs is rejected, because that logprob never reaches the generation worker)
* `trtllm-serve` with one-model speculative decoding: chat `logprobs=true` and completions `logprobs=1` return the
  sampled token's logprob, without `top_logprobs` (always `"raw"`)

Not supported:

* top-k logprobs: `logprobs > 0`, the dict format, or `top_logprobs`
* `logprobs_mode="processed"` with top-k, top-p, min-p, penalties, bias or bad words
* guided decoding and relaxed acceptance
* dynamic trees, suffix automaton and DSpark confidence scheduling
* `TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS` above 0

### Rejection sampling options

With `use_rejection_sampling=True`, a one-model speculative config verifies the drafts of a
non-greedy batch by rejection sampling, which keeps the output distribution of the target with
the request's sampling parameters. The prototype option `rejection_sample_method` on
`DecodingBaseConfig` chooses how the drafts are judged and requires `use_rejection_sampling=True`:
`standard` (default) is token-level rejection sampling, and `block` is block verification
([Sun et al., 2024](https://arxiv.org/abs/2403.10444)), which judges the drafted block jointly. It
is also lossless and accepts at least as many tokens in expectation, at the cost of a few more
kernels per verification step.

`block` is not supported with the dynamic tree (`use_dynamic_tree=True`), with relaxed
thinking-phase acceptance (`use_relaxed_acceptance_for_thinking=True`, which accepts drafts
without the rejection rule) or with DSpark confidence scheduling (which admits only greedy
requests under rejection sampling); those combinations are rejected when the config is built.

With a standalone DSpark drafter that has a Markov head, sampled drafts are drawn ancestrally
when the deployment drops the sampling filters with
`advanced_sampling_mode="no_topk_no_topp"`: each position is sampled from the drafter's
distribution given the token drawn before it, so the stored proposals are the drafter's own
joint distribution. A fused Triton chain draws the block with three launches per position and one
normalization at the end; on GB300 its sampler time stayed below the block sampler's at every
batch size measured, so the acceptance gain comes without extra per-step cost. The choice is made per deployment, not per request: under the default
`advanced_sampling_mode="full"`, a request that sets no top-k/top-p still takes the existing
path. `DSparkDecodingConfig.use_ancestral_draft_sampling=True` (prototype, off by default) extends
ancestral drawing to all other sampled drafts, which cost one sampler call per draft position; at
low concurrency that outweighs the acceptance gain.

```python
from tensorrt_llm.llmapi import MTPDecodingConfig

spec_config = MTPDecodingConfig(
    max_draft_len=3,
    use_rejection_sampling=True,
    rejection_sample_method="block",
)
```

### Vocab-parallel target tokens under tensor parallelism

With plain tensor parallelism (no attention DP, no pipeline or context
parallelism) and an evenly vocab-sharded LM head, the one-model MTP, MTP-Eagle,
Eagle3 (linear), draft-target, PARD and SA workers select their target tokens
from each rank's vocab shard of the target logits instead of gathering them:

* Greedy batches take the global argmax across the ranks: the same tokens as
  the gathered logits.
* Temperature-only batches are sampled from the gathered logits by default.
  With `TLLM_SPEC_VOCAB_PARALLEL_TEMPERATURE=1` (opt-in), they draw their target
  tokens by Gumbel-max on the shards instead when every sampled request sets
  only a `temperature` of at least 1e-4 (no `top_k` / `top_p` / `min_p`, no
  `seed`), the spec config enables neither rejection sampling nor penalties,
  there is no guided decoding, CUDA graphs are enabled and `watermark_config`
  is not set (with `cuda_graph_config.sampling_variants`, only if it lists
  `temperature_only`, which it accepts for MTP-Eagle only). The tokens follow
  the same distribution, softmax(logits / temperature), as the gathered sampler
  (up to a tail below ~4e-9 probability that is never drawn), but from a
  different random stream, so an unseeded request does not reproduce the tokens
  of a run that gathers the logits. A request that sets `seed`, or a
  temperature below 1e-4, keeps the gathered sampler.

`TLLM_SPEC_VOCAB_PARALLEL_ARGMAX=0` gathers the logits for greedy batches too.
The models that take the speculative fast paths (`spec_decode_fast_paths`) read
neither variable. Their MTP-Eagle workers also gather logits when a sampled
request has a positive temperature below 1e-4, so tied maxima retain their
sampling probabilities. With only `["greedy", "temperature_only"]` captured,
such batches run eagerly because they need the `advanced` variant.

## Beam search

Beam search is a decoding strategy that maintains multiple candidate sequences (beams) during text generation, exploring different possible continuations to find higher quality outputs. Unlike greedy decoding or sampling, beam search considers multiple hypotheses simultaneously.

To enable beam search, you must:

1. Enable the `use_beam_search` option in the `SamplingParams` object
2. Set the `max_beam_width` parameter in the `LLM` class to match the `best_of` parameter in `SamplingParams`

Parameter Configuration:
- `best_of`: Controls the number of beams processed during generation (beam width)
- `n`: Controls the number of output sequences returned (can be less than `best_of`)
- If `best_of` is omitted, the number of beams processed defaults to `n`
- `max_beam_width` in the `LLM` class must equal `best_of` in `SamplingParams`
- `length_penalty`: Controls how beams of different lengths are compared. Candidate beams are
  ranked by `cum_log_prob / length**length_penalty`, where `length` is the number of generated
  tokens. The default (`0.0`) ranks beams by their raw cumulative log-probability, which favors
  shorter sequences; values above `0.0` favor longer sequences. The `cumulative_logprob` values
  returned with the outputs remain unnormalized.
- `beam_search_diversity_rate`: Encourages beams to diverge from each other. During beam
  expansion, `diversity_rate * source_beam_index` is added to each candidate's ranking score,
  boosting candidates that expand from lower-ranked beams so that the selected beams do not all
  descend from the single strongest beam. Here `source_beam_index` is the rank of the beam a
  candidate expands from among the current step's input beams, ordered by their cumulative
  log-probability (`0` for the strongest beam, `1` for the next, and so on). The default (`0.0`)
  disables the adjustment.
- `early_stopping`: Controls when beam search stops. It is a three-state setting following
  Hugging Face: `1` (the default) ends generation as soon as `best_of` finished candidates
  exist; `0` and `2` are exhaustive, keeping a pool of finished candidates and continuing while
  an unfinished beam could still outscore the worst of them. The two differ in how optimistic
  that bound is: `0` measures attainability against the beams' current length, `2` ("never")
  against `max_seq_len` when `length_penalty > 0`. Any other integer is treated as `2`.

Beam search rejects the following combinations, raising an error at admission:

- **A decreasing `beam_width_array`.** Only non-decreasing schedules are supported; the
  semantics of narrowing mid-decode are not defined.
- **A `best_of` other than `max_beam_width`.** Every request in an engine runs at the same
  beam width, which admission enforces so that a mismatch is reported against the offending
  request. Mixing widths is a forward-time failure that aborts the whole batch: note that
  admission compares `best_of` against `max_beam_width` only, so requests whose
  `beam_width_array` puts them at different per-iteration widths in the same step still
  reach that failure.

The following example demonstrates beam search with a beam width of 4, returning the top 3 sequences:

```python
from tensorrt_llm import LLM, SamplingParams
llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8',
          max_beam_width=4,   # must equal SamplingParams.best_of
    )
sampling_params = SamplingParams(
        best_of=4,   # must equal LLM.max_beam_width
        use_beam_search=True,
        n=3,         # return top 3 sequences
    )
llm.generate(["Hello, my name is",
            "Hello, my name is"], sampling_params)
```

### With disaggregated serving

Beam search works with context-first disaggregated serving for dense-attention models. Both the
context and the generation workers need the C++ KV cache manager V2, the Python transceiver with
the NIXL backend, and the same `max_beam_width`:

```yaml
max_beam_width: 4
kv_cache_config:
  use_kv_cache_manager_v2: true
cache_transceiver_config:
  transceiver_runtime: PYTHON
  backend: NIXL
```

The context worker transfers the prompt's KV cache once and hands the first token and cumulative
log-probability of every beam to the generation worker, which expands the beams after the
transfer completes. A beam whose first token is the end token is handed off as well: the
generation worker builds the pool of finished candidates, so `early_stopping` and `n` apply there
and no completion is dropped. Block reuse remains supported. See
[Selecting the KV Cache Manager](kvcache.md#selecting-the-kv-cache-manager) for the V2 manager.

The following are not supported:

- **Generation-first scheduling** (`schedule_style: generation_first`). Only context-first
  scheduling, the default, hands the per-beam log-probabilities to the generation worker.
- **Pipelined KV transfer** (`cache_transceiver_config.enable_pipelined_transfer`). Admission
  rejects a context-only request whose beam width is greater than 1.
- **The C++ transceiver** (`transceiver_runtime: CPP`), which transfers beam width 1 only.
- **Hybrid Mamba and sparse-attention models.** Creating KV cache manager V2 fails at startup
  when `max_beam_width > 1`.
- **KV cache connectors** (`kv_connector_config`). The executor fails at startup when
  `max_beam_width > 1`.

### Over the OpenAI-compatible API

`length_penalty` and `early_stopping` now default to `null` in the HTTP schema, deferring to
the engine defaults (`0.0` and `1`) rather than restating them. Previously the schema defaulted
`length_penalty` to `1.0`, so a beam-search request that did not set it was normalizing scores
by sequence length; the same request now ranks by the raw cumulative log-probability. Set
`"length_penalty": 1.0` explicitly to keep the old ranking.

`early_stopping` accepts `false`, `true` and `"never"` over HTTP, mirroring HuggingFace, and is
translated to the engine's `0` / `1` / `2`. Integers outside that set are rejected by the
schema rather than silently reinterpreted.

## Logits processor

Logits processors allow you to modify the logits produced by the network before sampling, enabling custom generation behavior and constraints.

To use a custom logits processor:

1. Create a custom class that inherits from [`LogitsProcessor`](source:tensorrt_llm/sampling_params.py#L48) and implements the `__call__` method
2. Pass an instance of this class to the `logits_processor` parameter of `SamplingParams`

The following example demonstrates logits processing:

```python
import torch
from typing import List, Optional

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.sampling_params import LogitsProcessor

class MyCustomLogitsProcessor(LogitsProcessor):
    def __call__(self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: Optional[int],
        client_id: Optional[int]
    ) -> None:
        # Implement your custom inplace logits processing logic
        logits *= logits

llm = LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')
sampling_params = SamplingParams(
        logits_processor=MyCustomLogitsProcessor()
    )
llm.generate(["Hello, my name is"], sampling_params)
```

You can find a more detailed example on logits processors [here](source:examples/llm-api/llm_logits_processor.py).

# Helix Parallelism

Helix is a context parallelism (CP) technique for the decode/generation phase of LLM inference. Unlike traditional attention-FFN disaggregation (AFD) techniques, which spatially separate attention and FFN blocks onto different GPUs, Helix temporally separates them by reconfiguring the same GPUs.

For all details, see the original paper:
[Helix Parallelism: Rethinking Sharding Strategies for
Interactive Multi-Million-Token LLM Decoding](https://arxiv.org/pdf/2507.07120)

## How Helix Works

In Helix parallelism:

- **KV cache distribution**: The KV cache is partitioned across CP ranks during generation, with each rank responsible for a portion of the cached context
- **Attention computation**: Each rank computes partial attention over its local KV cache shard
- **Attention postprocessing**: Partial results are combined / corrected across ranks to produce the final attention output
- **FFN layers**: CP ranks are repurposed as tensor parallelism (TP) ranks for FFN/MoE layers, maximizing GPU utilization

## When to Use Helix

Helix parallelism provides performance benefits when **all** of the following conditions apply:

1. **Disaggregated serving**: Helix is designed for generation servers in a disaggregated (prefill/decode split) deployment architecture. Aggregated Helix, which runs prefill and decode on the same CP ranks, is now supported for dense MLA layers; see [Aggregated Helix](#aggregated-helix)
2. **Long input sequences**: Performance gains typically appear with input sequence lengths **>64K tokens** or more
3. **Low batch sizes**: Optimal for latency-sensitive workloads with high tokens/second/user requirements

On a typical latency vs. throughput Pareto curve, Helix targets operating points toward the right side (low latency, high per-user throughput).

## Supported Models

Helix parallelism currently supports models using **Multi-head Latent Attention (MLA)** on Blackwell GPU architecture:

- DeepSeek-V3 / DeepSeek-V3-Lite
- Kimi K3 (aggregated Helix)

## Configuration

### Configuration Parameters

Please set the following parameters for the generation servers in disaggregated mode. Example can be seen in the e2e accuracy test mentioned below. 

| Parameter | Description | Required |
|-----------|-------------|----------|
| `context_parallel_size` | Number of GPUs for context parallelism (≥2 for Helix) | Yes |
| `cp_config.cp_type` | Must be `"HELIX"` or `CpType.HELIX` | Yes |
| `cp_config.tokens_per_block` | Tokens per KV cache block | Yes |
| `kv_cache_config.tokens_per_block` | Must match `cp_config.tokens_per_block` | Yes |

### JSON Configuration (for YAML/JSON configs)

```json
{
    "context_parallel_size": 2,
    "cp_config": {
        "cp_type": "HELIX",
        "tokens_per_block": 32
    },
    "kv_cache_config": {
        "tokens_per_block": 32
    }
}
```

## Aggregated Helix

Without a cache transceiver, Helix runs aggregated: one executor runs both the
context and generation phases on the CP ranks. Aggregated Helix has these
requirements:

- Blackwell (SM100) or newer.
- MLA models with dense MLA attention only. Every sparse attention algorithm is
  rejected, including `skip_softmax`; Helix with sparse attention requires
  disaggregated serving.
- The TRTLLM attention backend.
- Chunked prefill (`enable_chunked_prefill=True`).
- KVCacheManagerV2 (`kv_cache_config.use_kv_cache_manager_v2=True`).

The following are not supported with aggregated Helix:

- An FP4 KV cache. Use a BF16 or FP8 KV cache.
- A disk cache tier, a remote cache level, or a KV cache connector.
- KV pool rebalance (`kv_cache_config.enable_kv_pool_rebalance`).
- Attention DP with `pipeline_parallel_size > 1`.
- Draft layers in the target's KV cache that store both K and V. DSpark is
  supported; see [Speculative Decoding with DSpark](#speculative-decoding-with-dspark).
- KV cache compression.

### KV Cache Block Reuse

Block reuse (`kv_cache_config.enable_block_reuse`) is supported with aggregated Helix
and not with disaggregated Helix. Under aggregated Helix:

- Reuse happens in whole ledger blocks of `tokens_per_block * context_parallel_size`
  tokens, so every CP rank reuses the same prefix. Partial-block reuse is turned off.
- Retention priorities are supported. A retention `duration_ms` (`decode_duration_ms` or a
  token range's `duration_ms`) is rejected, because each CP rank would expire blocks on its
  own clock.
- For models with recurrent-state layers, such as Kimi K3, snapshot points are moved down
  to ledger-block boundaries. Set `mamba_state_config.periodic_snapshot_interval` to a
  multiple of the ledger block so that no snapshot is lost.

### Speculative Decoding with DSpark

DSpark drafters run with aggregated Helix in one of two layouts:

- A drafter that reads a Helix-sharded context keeps its K latents in the
  target's KV cache, sharded by page over the CP ranks like the target's.
- Any other DSpark drafter keeps a separate draft KV cache manager without
  context parallelism, so every CP rank holds the whole draft pool.

With block reuse on, the draft pool joins the target's reuse, so a drafter with
a separate pool must read that pool's pages. If it falls back to a private
context arena instead, initialization fails with a `ValueError`; set
`kv_cache_config.enable_block_reuse=False` to run that drafter without reuse.

When `host_cache_size` is not set, the KV cache manager V2 provisions its
automatic host tier with DSpark too, so requests suspend to host memory under KV
pressure and resume later. Set `kv_cache_config.host_cache_size: 0` for a
GPU-only pool, where recompute pause reclaims pages instead. Suspension and
resume under KV pressure are validated at TP4 x CP2 with block reuse off.

## Disaggregated Helix

With a cache transceiver, each CP rank of the server holds only its slice of the
prompt of every request. The server therefore admits only `generation_only`
requests and rejects the others, so a prefill goes to a context server. It also
rejects a request that uses any of these:

- Logits post-processors (`logits_processor` or `apply_batched_logits_processor`).
- `exclude_input_from_output=False`.
- Beam search.
- A user-provided drafter (`UserProvidedDecodingConfig`).

`/health_generate` on such a server fails by design, because it sends an
ordinary request. Probe the server with `GET /health`, or probe generation
through the disaggregated frontend.

On KVCacheManagerV1, `max_tokens` is capped at `max_seq_len` less the largest
prompt slice a CP rank holds, and every rank sizes the KV cache a request needs
on arrival by that slice. Blocks go to the ranks whole, so that slice can be
larger than the prompt length divided by `context_parallel_size`.

A disaggregated Helix server fails at startup with any of these, which read
the prompt of a request in a way a CP rank cannot rebuild from its slice:

- Saving hidden states (`SaveHiddenStatesDecodingConfig`).
- Routed-expert capture (`enable_return_routed_experts`).
- KV cache block reuse set to `true` (`kv_cache_config.enable_block_reuse`).
- A KV cache connector (`kv_connector_config`).
- A hybrid Mamba or linear-attention model on KVCacheManagerV1.
- `scheduler_config.capacity_scheduler_policy: MAX_UTILIZATION` on KVCacheManagerV1, which
  evicts a request back to the prefill of a rank's slice.

When the deployment leaves `enable_block_reuse` unset, such a server turns block
reuse off with a warning. Options that need block reuse then fail at startup
instead, such as branch snapshots, SWA endpoint rewind and the disk copy options.
Such a server publishes no reusable KV cache blocks. With
`bounded_replay_on_generation: false` (the default), conditional disaggregation
therefore sends every request to it through a context server. Leave that
frontend option off with such a server, because it rejects a request that
skips the context server.

Such a server also refuses the speculative settings that turn speculation off
within a request: `max_concurrency`, `draft_len_schedule` and the acceptance-rate
gate. `AUTO` there keeps speculation on at every batch size.

Helix on KVCacheManagerV1 does not support speculative decoding, and the server
fails at startup with any `speculative_config`. A rank that holds no KV for a
decode step still rewinds the rejected draft tokens of that step there. Set
`kv_cache_config.use_kv_cache_manager_v2: true` to use speculation.

## Testing Helix with TensorRT-LLM

### Unit Test: MLA Module Correctness

This developer test is not included in TensorRT-LLM release containers. Follow the
[build-from-source workflow](../installation/build-from-source.md), then install the test dependencies:

```bash
python3 -m pip install -r requirements-dev.txt
```

The test requires at least two Blackwell GPUs; pytest skips it on unsupported hardware.

The simplest correctness test validates the [MLA attention module](../../../tensorrt_llm/_torch/attention/mla.py) with Helix enabled:

```bash
# Run the MLA Helix unit test
python3 -m pytest tests/unittest/_torch/attention/multi_gpu/test_mla_helix.py -v
```

This test verifies that attention outputs match between single-GPU and Helix-parallelized execution.

### End-to-End Accuracy test

For end-to-end validation, the accuracy benchmark evaluates DeepSeek-V3-Lite in disaggregated mode on MMLU and GSM8K benchmarks:

Test location: `tests/integration/defs/accuracy/test_disaggregated_serving.py`  
Test name: `TestDeepSeekV3Lite::test_auto_dtype_with_helix`

This test demonstrates proper disaggregated server configuration with Helix.

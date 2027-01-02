<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-5.3-Flash FP8 on 4x B200 / B300: deployment

This target (`glm_5_3_flash_fp8__sm_10x__tp4`) serves the GLM-5.3-Flash FP8 checkpoint on four Blackwell GPUs of one
node, B200 / GB200 (sm_100) or B300 / GB300 (sm_103), with tensor parallelism 4 and optional MTP speculative decoding at a fixed draft length of 3 or 4.
Compared with a standard
GLM-5.3-Flash deployment, it needs `modeling_v2: require` in the server config and a larger `--max_num_tokens`; its
CUDA kernels are in the glm5_next family library the build compiles.

## 1. Build

Build or install TensorRT LLM as usual, for a CUDA architecture list that includes `100` or `103` and with multi-device
support (the default): the build then compiles the target's kernels into `libth_modeling_v2_glm5_next.so`.

## 2. Hardware and checkpoint

- One node, 4x B200 or B300 (or one GB200 / GB300 tray of four GPUs), NVLink.
- The GLM-5.3-Flash FP8 checkpoint (128 x 128 block-FP8 experts and MLA projections).

## 3. Server config

`config.yaml`:

```yaml
modeling_v2: require          # select this ModelingV2 target; startup fails if the setup does not match it
speculative_config:
  decoding_type: MTP
  max_draft_len: 3            # one-model MTP-3 on the checkpoint's MTP layer
kv_cache_config:
  dtype: fp8
  free_gpu_memory_fraction: 0.5
  enable_block_reuse: false
cuda_graph_config:
  enable_padding: true
  max_batch_size: 64
enable_chunked_prefill: true
enable_attention_dp: false
disable_mm_encoder: true
moe_config:
  backend: AUTO
```

With the original block-FP8 weights, `kv_cache_config.dtype: auto` inherits the
checkpoint's unquantized KV format and stores latent keys and values in BF16.
Use `dtype: fp8` in the KV section to store E4M3 latents. Both modes keep the indexer
in BF16. BF16 latents take twice the bytes per latent row. Size the cache for the
intended context length and concurrency.

## 4. Launch

```bash
trtllm-serve /path/to/GLM-5.3-Flash \
  --backend pytorch --tp_size 4 --ep_size 1 \
  --max_batch_size 64 --max_num_tokens 32768 --max_seq_len 131072 \
  --trust_remote_code --config config.yaml
```

For expert parallelism, use `--tp_size 4 --ep_size 4`. Each rank then holds 72 complete
routed experts and one quarter of the shared expert. The layer routes over all 288 experts,
computes only the local contributions and reduces them across the four ranks. Both the
decoder and MTP layer use TRTLLM-Gen for this layout. The measurements below use EP1.

What differs from a standard deployment:

- `--max_num_tokens 32768`: long prompts prefill in larger chunks. The measurements below use it; the default
  token budget has not been measured on this target.
- `--max_seq_len 131072` is the model's context limit. The throughput measurements below use prompts
  up to 13K tokens. The four-GPU MTP4 prefix-reuse regression checks a 65,472-token prompt with a
  49,152-token shared prefix, FP8 KV, and periodic 16,384-token KDA snapshots. It compares greedy
  token IDs and log probabilities on identical prefill chunk boundaries. Other chunk layouts can
  change rounding and the resulting token sequence.
- Without the glm5_next family library (a build whose CUDA architectures include neither `100` nor `103`, or without multi-device
  support) the target is not selected, and `modeling_v2: require` fails at startup.
- Keep the all-reduce strategy at its default (AUTO, or ONESHOT): the target runs the one-shot all-reduce, whose
  workspace its fused kernels share, and routing declines other strategies.

## 5. Check

- The server log shows `modeling_v2: ModelingV2Glm53FlashFp8Sm10xTp4 built`.

## 6. Measured

One node of 4x B200, the config and launch above, against the built-in GLM-5.3-Flash model (`modeling_v2: off`)
with the same settings on the same node. Throughput: 13K-token prompts, 33 output tokens (ignore_eos,
temperature 0), the median of two runs of 32 requests at C1 and 64 or 128 at C8 / C32 / C64.

| | built-in | this target |
| --- | --- | --- |
| C1 TTFT p50 | 271 ms | 205 ms |
| C1 output tok/s/user p50 | 397 | 492 |
| C8 output tok/s | 126 | 175 |
| C32 output tok/s | 135 | 193 |
| C64 output tok/s | 135 | 198 |
| KV-cache memory per rank (`free_gpu_memory_fraction` 0.5) | 45.2 GiB | 44.0 GiB |
| GSM8K, accuracy harness, no speculation | 93.2% | 92.5% |
| GSM8K, accuracy harness, MTP-3 | 92.3% | 93.1% |
| MTP-3 acceptance length (accuracy harness) | 3.382 | 3.380 |
| GSM8K, 400 questions through the server, MTP-3 | 98.5% | 99.0% |

The accuracy-harness rows are `test_accuracy.py` (5-shot, no chat template, the CI protocol); the last row asks
the server above zero-shot through its OpenAI chat endpoint (greedy, chat template), a different protocol.

## Sampling for RL rollouts

For stochastic rollouts, the one-model MTP worker can sample draft tokens and verify
them with rejection sampling. Start with three drafts. Four drafts increase the number
of tokens each request verifies per step from four to five. Measure the time to finish
all trajectories at the intended concurrency before choosing the longer chain.

```yaml
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
  use_rejection_sampling: true
  use_relaxed_acceptance_for_thinking: false
```

Leave `draft_moe_dtype` on `auto`. For each generated token, request the
target model's log probability with `logprobs=0` and `logprobs_simple_format=True`.
At temperature 1 without filters, the raw log probability matches the sampling
distribution. If only temperature changes, use `logprobs_mode="processed"` and apply
the same temperature when scoring on the trainer. One-model speculative decoding
does not support processed log probabilities with top-k or top-p filtering.

`lm_head_output_dtype: float32` makes the target and draft heads store the FP32 GEMM
accumulator, so the logits that the log probabilities come from are never rounded to
BF16. On 4x GB300 it leaves the step times unchanged within noise, and greedy outputs
of a set of long prompts match the BF16 head token for token.

`draft_lm_head_dtype: mxfp8` projects the draft passes with an FP8 copy of each GPU's
LM head shard instead of the head itself: E4M3 with one power-of-two scale per 128 x 128
block (an MXFP8 weight whose 32-wide scales are uniform over each block), about 160 MB per
GPU. The copy is made at load and written again in place after every weight update of
`lm_head.weight`. The GEMM quantizes the draft rows to MXFP8 and returns BF16 logits.
A draft pass then reads half the bytes: on 4x GB300 its GEMM takes 25 to 28 us for up to
96 requests instead of the BF16 head's 44 to 54 us. The drafts come from slightly
different logits, which changes which drafts are proposed and how many are accepted, but
not the distribution of the emitted tokens or the greedy outputs: the target head and its
log probabilities stay as they are. In multi-turn rollouts at temperature 1, the expected
acceptance of each draft position, computed for both heads on the same positions, differed
by less than 1e-4. Draft passes of more than 256 requests use the head.

With rejection sampling, the MTP worker samples and verifies with this target's kernels:

- Each draft token is drawn from `softmax(logits / T)` of the draft head, and that
  proposal is stored for the next step's acceptance. The request's top-k, top-p and
  min-p filters shape the target distribution but not the proposal. Rejection sampling
  emits tokens from the target distribution for any proposal, so with filters only the
  share of accepted drafts changes.
- The acceptance makes the built-in kernel's decisions from the same random numbers.
  After a rejection it draws from the residual distribution on many programs per
  request; a drawn token can differ from the built-in kernel's where the random
  threshold falls within rounding of a running sum.
- The first draft pass runs its FFN and norms only on the rows the later passes read
  (`TLLM_SPEC_DISABLE_DRAFT_ROW_PICK=1` runs them on every row).

The target distribution and the target log probabilities stay the built-in ones, and a
greedy row's draft is the argmax of its logits. `TRTLLM_GLM53_SPEC_TAIL=0` keeps the
built-in draft sampler, acceptance and draft-loop bookkeeping.

## Decode all-reduce and mHC boundary

Decode steps of up to 128 rows (32 requests at MTP-3) run each sublayer's TP all-reduce
and the mHC boundary after it (the post-mapping, the next sublayer's pre-mapping and its
input RMSNorm) as one kernel on the one-shot all-reduce's workspace. The residual streams
are the separate kernels' bit for bit. The mixer sums on BF16 tensor cores in its own
order, so the layer input can differ from the separate path by up to 2 BF16 ulp and
greedy outputs can change. The kernel needs its clusters of 16 CTAs resident at once
(seven on GB300 for 128 rows); a device that holds fewer takes fewer rows, and larger
steps run the separate path. `TRTLLM_GLM53_FUSED_BOUNDARY=0` keeps every step on the
separate all-reduce and `Mhc.fused_hc`.

After an MoE layer that runs on the decode MoE engine (8 to 128 rows), the boundary takes
the experts' FP32 partials and adds them before its push, in the engine's order (the shared
expert, then the eight picks, rounded once to BF16). The engine's CTAs then end with their
last unit instead of waiting for each other to combine; the partial, and every output, is
the engine's combine bit for bit.

## Decode GEMMs on GB300

The BF16 projections of steps of up to 128 rows run FlashInfer's low-M CuTe DSL GEMMs (the
direct, cluster split-K and warp split-K kernels and the TGV GEMM) at a tactic per shape and row
count measured on GB300 (`ops/gemm/low_m_bf16_gemm.py`; B200 keeps its own table), cuBLAS
elsewhere. On GB300 a KDA layer computes `[q; k; v]` and `[f_a; g_a; b]` of its generation rows
as one GEMM over the stacked weight, and an MLA layer `[q_a; kv_a]` and the indexer's
`[k; gate; weights]` as one GEMM over their BF16 copies (two GEMMs side by side at 17-32 rows);
the indexer query GEMM runs before the query GEMM. The
MLA projections take their dequantized BF16 copies up to 128 rows instead of quantizing the
activations to FP8. The router logits of 12 to 128 rows come from the cluster split-K kernel with
an FP32 output, one tactic for every row count, so a row's logits do not depend on the other
rows of the step. Every kernel accumulates BF16 products in FP32; they sum in other orders than
the kernels they replace, so greedy outputs can change. The kernels these GEMMs and the router
take at any row count compile at load (`precompile_gemms`): context chunks and the draft passes
of mixed steps reach row counts that the decode graphs of the warmup do not.
`TRTLLM_GLM53_GB300_GEMMS=0` keeps a GB300 on the B200 choices.

## KDA MTP verify

Verify steps with the FP32 recurrent state and up to three drafts run the target's KDA verify kernel
(`kernels/ssm/kda_mtp_verify.py`, CuTe DSL): one CTA of 256 threads per (head, request), the chunk recurrence
on warp-level tensor cores in 3xTF32 with the state in registers. It computes q, k, the gates, beta and v with
the instructions of the shared Kimi kernels, so the replay caches and conv windows are theirs bit for bit. The
committed state is within about 5e-7 of the FP32 token-by-token reference (the shared kernels: about 5e-5 of the
largest entry), and about 4% of the BF16 outputs differ from the shared kernels' by one ulp, so greedy outputs
can change. Other verify calls (a BF16 state, more drafts) run the shared kernels. The kernel compiles on its
first call per operand layout, in the engine's warmup.

On GB300, generation-only verify steps of at most 9 requests (one CTA per SM) run the kernel in its gated form
(`ops/ssm/kda_mtp_decode.py`, `kda_mtp_decode_gated`): it computes the forget-gate and output-gate logits from
the one-GEMM projection's `[f_a; g_a]` columns itself (bf16 tensor-core MMAs over K in order, fp32
accumulation rounded once: the bits of the batched GEMM it replaces), launches as a programmatic dependent of
the input projection and reads the state, the replay caches and the weights before its grid-dependency wait.
The gated kernel releases `o_proj` after its precompute, so `o_proj` streams its weights into shared memory
while the verify runs. Outputs, states and caches are those of
the unfused layer bit for bit.

## Sparse MLA decode selection

Generation rows (decode, verify windows and the MTP draft passes) select their top-2048 positions on
the target's CuTe DSL kernel (`kernels/attention/kpool_select_decode.py`). One CTA per row holds
pool scores in registers and finds the 512th highest pool with an exact radix selection on
shared-memory histograms. The 512-thread CTA skips the common high bits. On GB300 with up to
32 rows and at most 18,432 scores per row, 1,024 threads process 12 bits per pass. The
selected pools are expanded to latent-cache rows with the row's page slots read once. The packed
rows, lengths and masks are `kpool_select`'s bit for bit, ties included. The selection, and in
calls of up to 32 rows the prologue, the scorer and the value projection, launch with programmatic
dependent launch. `TRTLLM_GLM53_DECODE_SELECT=0` keeps `kpool_select`. The kernel compiles once per
table width and CTA size in the engine's warmup.

At up to 32 generation rows on GB300 with FP8 KV, the prologue also refreshes the touched
four-member pools. Each pool has a single writer that reads cached members and normalizes
new members directly from the input projection. The query branch combines the absorbed key
product, BF16 rounding and saturating FP8 cast. At up to eight rows it prefetches 16 MiB of
the output weight on the same stream. For seven or eight four-row verification windows with
32-token pages, the scorer shares key tiles across each request's rows. Each row retains its
own visible length, dot products and reduction order. The absorbed value product uses a
16 by 64 output tile for up to 32 rows on GB300.

## Breakable prefill CUDA graphs

The decoder captures row-local work and TP collectives at fixed token counts.
With MTP rejection sampling, the graph also includes the KDA projections, the reset
of fresh recurrent states, the output norm of the context rows, the zeroing of padding
rows and the seeding of the verify replay windows; these read the step's row and request
counts and its context slots from device buffers refreshed before every replay. Between
segments, each KDA layer runs only the context rows' prefill convolution and recurrence
and the verification windows' fused verify, on launch plans the step's layers share,
with the same kernels and arguments as an eager step.

For buckets of up to 16,384 tokens split evenly over TP ranks, the graph can run
sparse MLA on the context and verification rows together. It uses the BF16
generation indexer and the corrected length of each query. Padding contributes no
cache writes. Longer buckets, and buckets whose score matrix exceeds the workspace
budget (an FP32 score per row and pool of the longest block table, at most 2^26 per
rank), use the split FP8 context scorer between segments. The output head and the
MTP worker receive only live rows.

These optional settings cover prefill steps of up to 16,384 tokens.

```yaml
prefill_cuda_graph_backend: breakable
prefill_capture_num_tokens: [128, 256, 512, 1024, 2048, 4096, 8192, 12288, 16384]
```

Prefill and generation select sparse pools with the same tie rule and visit them in
ascending order. Changing the bucket can change the indexer precision and GEMM or mHC
tactics. Check rollout log probabilities against the trainer at the batch sizes
and capture buckets used for training.

The MTP worker of a step with context rows runs after the decoder, outside these
graphs. Its first draft pass covers every row of the step; the later passes see one
row per request. The target's worker records the later passes, and the attention of
the first pass's generation rows, as CUDA graphs the first time it meets a request
count and replays them in later steps with that count, the same launches as the eager
passes. `TRTLLM_GLM53_DRAFT_PASS_GRAPHS=0` keeps them eager.

## Sequence-parallel collectives

Steps with context rows all-gather and reduce-scatter their rows with peer-store kernels
over NVLink rather than NCCL. The results are NCCL's bit for bit: the reduce-scatter adds
in the order of the NCCL ring on four GPUs. The kernels need peer access between the four
GPUs and a workspace on each of 16 KiB per token of the engine's token budget (512 MiB at
`--max_num_tokens 32768`). Without peer access, and for blocks the workspace does not hold,
the target uses NCCL. The target and draft heads all-gather their vocabulary shards with
the same kind of kernel and workspace, the target's straight into FP32, bit for bit NCCL's
gather and the widening after it. `TRTLLM_GLM53_SP_PUSH=0` keeps every step on NCCL.

The MoE layers of these steps combine each row's experts' outputs with the shared expert's
inside the reduce-scatter: each CTA combines its rows of every rank's block and stores them
straight into that rank's receive slot, with the order and roundings of the separate combine
kernel, so the result is unchanged. The kernel leaves four SMs free for the executor's
collectives.

## Updating the rollout policy

Start with the block-FP8 checkpoint and `load_format: auto`. Set `modeling_v2: require`,
TP4, MoE EP1 or EP4, BF16 or FP8 KV and `disable_mm_encoder: true` on the generation workers. Use the
checkpoint's quantization configuration. A trainer can send unquantized weights even
though the engine uses FP8. Workers that check `supports_bf16_refit` should pass these
tensors through to the model without applying an expert-only quantizer.

Each bucket contains whole, unsharded Hugging Face tensors with their checkpoint names
(`model.language_model.*` and `lm_head.weight`). For each block-FP8 projection, send
either a BF16 or FP32 weight, or an E4M3 weight and its FP32 `weight_scale_inv`.
EP1 slices the intermediate before quantizing. EP4 accepts full expert tensors on the
owning rank and skips the other ranks' expert keys. Shared projections keep their TP split. Weight and scale may arrive in
separate buckets. Omitted projections, including a frozen MTP layer, keep their values.
With `draft_lm_head_dtype: mxfp8`, `finalize_weight_update()` also writes the FP8 copy
of an updated `lm_head.weight` in place.

Use the worker's weight-update lifecycle on all ranks inside one executor control
action. Call `begin_weight_update()` once, `model_loader.reload(model, bucket,
allow_partial_loading=True)` for each bucket, then `finalize_weight_update()` once.
For a non-draining update call `recompute_active_requests()` before
`finish_weight_update()` so live requests prefill again under the new policy. The
finish hook resets prefix reuse. Updates write into the storage captured by CUDA
graphs. After a failed update, keep the engine out of service until a complete
successful refit or a restart, since aborting does not roll back completed copies.

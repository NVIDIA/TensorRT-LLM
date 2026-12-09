# Nemotron 3 Ultra NVFP4 on four GB200 GPUs

The initial cached WCE benchmark enabled seven tuning switches. Subsequent
experiments evaluated MoE output fusion and MTP last-query attention.
It used attention DP4, expert parallelism across four GPUs, CuTe DSL main
experts, MTP5 with replay, FP16 recurrent state with five Philox rounds,
and FP8 KV with prefix reuse. The fixed-length workload used 40 concurrent
requests, 88,400 input tokens and 795 output tokens per request. Each arm
completed 40 full-length warmup requests and 120 measured requests, with
90.92% of input tokens served from cache.

| Environment variable (common prefix `TRTLLM_ULTRA_`) | WCE setting | Observed effect on the fixed workload |
| --- | --- | --- |
| `ADP4_COMPACT_MOE` | 1 (CuTe DSL default) | Compact exchange increased throughput from 2,577 to 2,800 output tokens/s in a matched CuTe DSL run. |
| `MTP_ROW_PICK` | 1 | Selecting rows after attention increased throughput from 2,811 to 2,854 output tokens/s with the other four fusions off. |
| `MAMBA_NORM_FP8` | 1 | Fusing Mamba norm and quantization increased throughput from 2,811 to 2,837 output tokens/s with the other four fusions off. |
| `SHARED_RELU2_FP8` | 1 | Adding this to row pick and fused Mamba norm gave 2,823 vs. 2,827 output tokens/s. The combined path was exercised. |
| `MTP_INPUT_FUSION` | 1 | Adding draft input fusion to those first three switches raised throughput from 2,789 to 2,931 output tokens/s. |
| `SSM_INIT_FUSION` | 1 | Adding initial-state fusion to the previous four gave 2,903 vs. 2,931 output tokens/s, and P95 TTFT of 6.466 vs. 6.490 s. |
| `CAKE_SSD` | 1 | Switching prefill from Triton SSD to Cake with the five fusions enabled gave 2,905 vs. 2,885 output tokens/s and reduced P95 TTFT from 6.367 to 6.144 s. |
| `ADP4_UNPAD_MOE` | 0 (experimental) | Omitting padded expert rows raised throughput from 2,954 to 3,063 output tokens/s in one trial. Full GSM8K strict scores fell by seven answers at the 8K budget in both run orders. |
| `MOE_OUTPUT_FUSION` | 1 (CuTe DSL default) | Fusing the expert output sum and residual RMSNorm increased output throughput from 3,208 to 3,270 tokens/s in a paired 4K-budget comparison. |
| `MTP_LAST_QUERY` | 0 (experimental) | The opt-in path computes the last query for one or two pure-prefill sequences with 1,024–4,096 new rows and at least 80,000 KV tokens per sequence. Nine eligible shapes matched the native BF16 results and FP8 KV bytes. |

For CuTe DSL, compact exchange falls back to BF16 hidden-state exchange
when input scales differ across expert-parallel ranks. Explicit compact or
unpadded exchange requires matching scales. Setting `TRTLLM_ULTRA_ADP4_COMPACT_MOE`
to `0` disables compact exchange.

Each comparison uses arms from the same run. The five fusion comparisons
and Cake used an 8,192-token scheduling budget. In a separate run with a
4,096-token budget and breakable prefill graphs, the seven enabled switches
together delivered 3,286 output tokens/s with P95 TTFT of 5.702 s. The
matched built-in ADP4 target delivered 3,198 output tokens/s at 5.771 s.

**Accuracy.** Full five-shot GSM8K used 1,319 questions with greedy
generation. The strict exact-match counts below compare off → on within
each pair. Row pick, Mamba norm and shared ReLU² were evaluated together,
as were MTP input and SSM initial-state fusion. Those comparisons support
bundle-level accuracy reporting only.

| Change | Strict correct, off → on |
| --- | --- |
| Compact MoE | 1,247 → 1,245 |
| Row pick + Mamba norm + shared ReLU² | 1,245 → 1,244 |
| MTP input + SSM initial-state fusion | 1,249 → 1,244 |
| Cake SSD | 1,244 → 1,246 |
| Unpadded MoE, fixed 4K budget | 1,245 → 1,244 |
| Unpadded MoE, fixed 8K budget, two run orders | 1,252 → 1,245 and 1,250 → 1,243 |

The MoE output fusion pair scored 1,246 → 1,249 correct on full GSM8K. An earlier last-query trial with broader eligibility scored 1,250 → 1,244. The current long-context guard excludes those short GSM8K prompts; its validation covers the nine long-context shapes above.

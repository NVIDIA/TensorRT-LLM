# Nemotron 3 Ultra NVFP4 on four GB200 GPUs

The cached WCE benchmark enabled seven of the eight opt-in switches below.
It used attention DP4, expert parallelism across four GPUs, CuTe DSL main
experts, MTP5 with replay, FP16 recurrent state with five Philox rounds,
and FP8 KV with prefix reuse. The fixed-length workload used 40 concurrent
requests, 88,400 input tokens and 795 output tokens per request. Each arm
completed 40 full-length warmup requests and 120 measured requests, with
90.92% of input tokens served from cache.

| Environment variable (common prefix `TRTLLM_ULTRA_`) | WCE setting | Observed effect on the fixed workload |
| --- | --- | --- |
| `ADP4_COMPACT_MOE` | 1 | Compact exchange increased throughput from 2,577 to 2,800 output tokens/s in a matched CuTe DSL run. |
| `MTP_ROW_PICK` | 1 | Selecting rows after attention increased throughput from 2,811 to 2,854 output tokens/s with the other four fusions off. |
| `MAMBA_NORM_FP8` | 1 | Fusing Mamba norm and quantization increased throughput from 2,811 to 2,837 output tokens/s with the other four fusions off. |
| `SHARED_RELU2_FP8` | 1 | Adding this to row pick and fused Mamba norm gave 2,823 vs. 2,827 output tokens/s. The combined path was exercised. |
| `MTP_INPUT_FUSION` | 1 | Adding draft input fusion to those first three switches raised throughput from 2,789 to 2,931 output tokens/s. |
| `SSM_INIT_FUSION` | 1 | Adding initial-state fusion to the previous four gave 2,903 vs. 2,931 output tokens/s, and P95 TTFT of 6.466 vs. 6.490 s. |
| `CAKE_SSD` | 1 | Switching prefill from Triton SSD to Cake with the five fusions enabled gave 2,905 vs. 2,885 output tokens/s and reduced P95 TTFT from 6.367 to 6.144 s. |
| `ADP4_UNPAD_MOE` | 0 (experimental) | Omitting padded expert rows raised throughput from 2,954 to 3,063 output tokens/s in one trial. Full GSM8K strict scores fell by seven answers at the 8K budget in both run orders. |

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

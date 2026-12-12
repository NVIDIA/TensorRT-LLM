# L0 test-db duplicate scan

Every line of the 35 working-tree `l0_*.yml` files was treated as newly added and passed through `find_duplicate_issues` in `scripts/check_l0_test_db.py`. The check reports a duplicate only when both occurrences run for the same mako aside from pre-merge versus post-merge. A pre-merge entry covered only by a post-merge entry is acceptable.

**9 issues:** 7 identical entries, 2 entries contained by a broader one on the same stage.

## Identical entries

The same entry is listed on a pre-merge stage and its post-merge twin.

### `l0_h100.yml`

Mako: `auto_trigger=others, backend=pytorch, gpu=dgx_h100, orchestrator=mpi, system_gpu_count=1`.

Stages: `DGX_H100-PyTorch-1` (block 0) and `DGX_H100-PyTorch-Post-Merge-1` (block 4).

| Entry | Pre-merge line | Post-merge line |
|---|---:|---:|
| `accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_bfloat16[mtp_nextn=2-attention_dp=True-cuda_graph=True-overlap_scheduler=True-torch_compile=False-enable_chunked_prefill=False-v2_kv_cache=False]` | 165 | 416 |
| `accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_bfloat16[mtp_nextn=2-attention_dp=True-cuda_graph=True-overlap_scheduler=True-torch_compile=False-enable_chunked_prefill=False-v2_kv_cache=True]` | 166 | 417 |
| `llmapi/test_llm_api_pytorch_t5.py::test_t5_pytorch_generate_encoder_decoder_end_to_end[bf16-kv-v2-cuda-graph-on-greedy-overlap-t5-small]` | 221 | 357 |
| `llmapi/test_llm_api_pytorch_whisper.py::test_whisper_pytorch_feature_combinations[bf16-kv-v2-decoder-graphs-on-greedy]` | 225 | 366 |

### `l0_dgx_b200.yml`

Mako: `auto_trigger=others, backend=pytorch, gpu=dgx_b200, orchestrator=mpi, system_gpu_count=4`.

Stages: `DGX_B200-4_GPUs-PyTorch-1` (block 1, line 140) and `DGX_B200-4_GPUs-PyTorch-Post-Merge-1` (block 5, line 335).

Both lines are `accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_bfloat16_4gpus[pp4-mtp_nextn=0-attention_dp=False-cuda_graph=False-overlap_scheduler=False-torch_compile=False] TIMEOUT (60)`.

### `l0_a10.yml`

Mako: `auto_trigger=others, backend=pytorch, gpu=a10, orchestrator=mpi, system_gpu_count=1`.

Stages: `A10-PyTorch-1` (block 0, line 96) and `A10-PyTorch-Post-Merge-1` (block 1, line 267).

Both lines are `disaggregated/test_disaggregated.py::test_disaggregated_benchmark_gen_only_insufficient_kv`.

### `l0_gb300.yml` and `l0_gb300_multi_gpus.yml`

Mako: `auto_trigger=others, backend=pytorch, gpu=gb300, orchestrator=mpi, system_gpu_count=4`.

| Entry | Pre-merge | Post-merge |
|---|---|---|
| `unittest/_torch/kernels/parallel` | `l0_gb300.yml` line 75, block 0, `GB300-4_GPUs-PyTorch-1`, written with `TIMEOUT (90)` | `l0_gb300_multi_gpus.yml` line 83, block 0, `GB300-4_GPUs-PyTorch-Post-Merge-1` |

## Contained entries

The narrower entry and the broader entry both run on the same stage. A pre-merge entry covered only by a post-merge entry is not listed.

### `l0_b200.yml`

Mako: `auto_trigger=others, backend=pytorch, gpu=dgx_b200, orchestrator=mpi, system_gpu_count=1`.

Covered by `unittest/_torch/modules/mamba` at line 274:

| Narrower entry | Line |
|---|---:|
| `unittest/_torch/modules/mamba/test_gdn_mtp_replay.py` | 199 |

### `l0_cpu.yml`

Mako: `auto_trigger=others, backend=generic, gpu=cpu, orchestrator=mpi, system_gpu_count=0`.

Covered by `unittest/_torch/kv_cache_compression` at line 113:

| Narrower entry | Line |
|---|---:|
| `unittest/_torch/kv_cache_compression/test_quantization_for_cold_page.py` | 258 |

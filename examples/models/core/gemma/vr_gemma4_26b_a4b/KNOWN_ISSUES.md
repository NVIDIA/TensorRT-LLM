# Known issues

Engine notes for anyone extending these runs.

1. **Token budget with MTP.** With speculative decoding every active request takes `1 + max_draft_len` tokens of the per-iteration budget (`max_num_tokens`). With the default budget the server schedules only part of a large batch, so the 8k recipes raise it to 65536.
2. **`speculative_config.draft_len_schedule` fails in this image.** The server stops with a KV cache manager error and hangs. The recipes use a fixed `max_draft_len`.
3. **Keep the FlashInfer attention backend and the FP8 KV cache.** `attn_backend: TRTLLM` and an NVFP4 KV cache abort at start-up for this model.
4. **Host memory during model load.** One server needs a large amount of host memory while loading the checkpoint. If you run several single-GPU servers on one node, start them one at a time and check host memory before using all four GPUs.
5. **Startup:** allow several minutes for the server to become healthy (weight loading and CUDA-graph capture); `job.sbatch` waits up to 25 minutes.

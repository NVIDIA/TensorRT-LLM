# LongLive 2.0 quality case

The reference contains six RGB frames from a 61-frame text-to-video clip.
The sampled frames include the frames before and after the first chunk boundary.
The test runs the streaming example and checks both chunks and the sampled frames.
The [golden metadata](../../../../examples/visual_gen/golden/visual_gen_lpips/longlive_lpips_golden_frames.json) gives the generation settings and LPIPS limits.

Generate the reference with the upstream `CausalDiffusionInferencePipeline` at
commit `9fe46dbf4166b33f86c22789b4f08d657f55a785`. Load the merged BF16
generator at revision `8521079b863720a57c1a8d9b19c8d9e6ccb04c0f`.
Use the native Wan tokenizer, text encoder, and VAE at revision
`921dbaf3f1674a56f47e83fb80a34bac8a8f203e`.
[LongLive source](https://github.com/NVlabs/LongLive/tree/9fe46dbf4166b33f86c22789b4f08d657f55a785/LongLive2.0)
· [Generator](https://huggingface.co/Efficient-Large-Model/LongLive-2.0-5B/tree/8521079b863720a57c1a8d9b19c8d9e6ccb04c0f)
· [Wan components](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)

Use the upstream `configs/inference.yaml` with these settings.

| Setting | Value |
| --- | --- |
| Prompt for both chunks | A small silver robot walks through a bright laboratory. |
| BF16 CUDA noise shape | `(1, 16, 48, 16, 16)` |
| Noise seed | `0` |
| Attention | PyTorch SDPA for both upstream attention entry points |
| RoPE and AdaLN | Eager upstream implementations |
| Multi-shot sink | Off |
| VAE | Native Wan 2.2 batch decoder |
| Frame indices | `0, 14, 28, 29, 45, 60` |

Run on one H100 NVL. Convert the decoded RGB pixels from `[0,1]` to `uint8`
after multiplying by `255`. Store `indices` and `frames` in the compressed NumPy archive.
Put the NumPy archive in `visual_gen_lpips_golden_media_longlive.zip`.

For CI, stage the merged `model_bf16.pt` in `LLM_MODELS_ROOT/LongLive-2.0-5B`.
Stage the Diffusers Wan components in `LLM_MODELS_ROOT/Wan2.2-TI2V-5B-Diffusers`.
Use the revision in `WAN_COMPONENTS_REVISION`. [Checkpoint configuration](../../../../../../../tensorrt_llm/_torch/visual_gen/modeling_v2/models/longlive/checkpoint.py)

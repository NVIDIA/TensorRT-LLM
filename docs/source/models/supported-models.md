(support-matrix)=
# Supported Models

The following is a table of supported models for the PyTorch backend:

| Architecture                         | Model                              | HuggingFace Example                          |
| ------------------------------------ | ---------------------------------- | -------------------------------------------- |
| `AfmoeForCausalLM`                   | Arcee Foundation MoE (Trinity)     | `arcee-ai/Trinity-Mini`                      |
| `ApertusForCausalLM`                 | Apertus                            | `swiss-ai/Apertus-8B-Instruct-2509`          |
| `Apertus1p5ForConditionalGeneration` [^22] | Apertus 1.5 (text input)     | `swiss-ai/Apertus-v1.5-8B`                   |
| `BartForConditionalGeneration`       | BART                               | `facebook/bart-large-cnn`                    |
| `BeamForCausalLM`                   | [Beam (Reflection AI)](../deployment-guide/deployment-guide-for-beam-on-trtllm.md) | `reflection/Beam-1.0-501B-A23B-NVFP4` |
| `BertForSequenceClassification`      | BERT-based                         | `textattack/bert-base-uncased-yelp-polarity` |
| `Cohere2ForCausalLM`                 | Command A                          | `CohereLabs/c4ai-command-a-03-2025`          |
| `DeciLMForCausalLM`                  | Nemotron                           | `nvidia/Llama-3_1-Nemotron-51B-Instruct`     |
| `DeepseekV3ForCausalLM`              | DeepSeek-V3, Kimi-K2               | `deepseek-ai/DeepSeek-V3`                    |
| `DeepseekV32ForCausalLM`             | DeepSeek-V3.2                      | `deepseek-ai/DeepSeek-V3.2`                  |
| `DeepseekV4ForCausalLM` [^11]        | DeepSeek-V4                        | `deepseek-ai/DeepSeek-V4-Pro`                |
| `DeepseekV41ForCausalLM` [^24]      | DeepSeek-V4.1 text decoder (Flash on SM100-family and SM120 GPUs) | — |
| `DeepseekV41ForConditionalGeneration` [^24] | DeepSeek-V4.1 (Flash on SM100-family and SM120 GPUs) | — |
| `ErgoForCausalLM` [^41]              | Amazon Ergo                        | `Amazon-FMR/Ergo`                            |
| `Exaone4ForCausalLM`                 | EXAONE 4.0                         | `LGAI-EXAONE/EXAONE-4.0-32B`                 |
| `ExaoneMoeForCausalLM`               | K-EXAONE, K-EXAONE 2.0             | `LGAI-EXAONE/K-EXAONE-236B-A23B`, `LGAI-EXAONE/K-EXAONE-2.0-750B-A37B` |
| `Gemma3ForCausalLM`                  | Gemma 3                            | `google/gemma-3-1b-it`                       |
| `Gemma4ForConditionalGeneration`     | Gemma 4                            | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it` |
| `Gemma4UnifiedForConditionalGeneration` | Gemma 4 12B Unified (encoder-free) | `google/gemma-4-12B`, `google/gemma-4-12B-it`              |
| `Gemma4AssistantForCausalLM`         | Gemma 4 MTP assistant              | `google/gemma-4-E2B-it-assistant`, `google/gemma-4-E4B-it-assistant`, `google/gemma-4-26B-A4B-it-assistant`, `google/gemma-4-31B-it-assistant` |
| `Glm4MoeForCausalLM`                 | GLM-4.5, GLM-4.6, GLM-4.7          | `THUDM/GLM-4-100B-A10B`                      |
| `GlmMoeDsaForCausalLM`               | GLM-5, GLM-5.2, GLM-5.3            | `zai-org/GLM-5`, `zai-org/GLM-5.2`, `zai-org/GLM-5.3` |
| `Glm5NextForConditionalGeneration` [^20] | GLM-5.3-Flash                 | `zai-org/GLM-5.3-Flash`, `nvidia/GLM-5.3-Flash-NVFP4` |
| `GptOssForCausalLM`                  | GPT-OSS                            | `openai/gpt-oss-20b`, `openai/gpt-oss-120b`  |
| `Inkling2ForConditionalGeneration` [^36] | Inkling 2 (text input)         | `thinkingmachines/Inkling-2-Small`           |
| `KimiK25ForConditionalGeneration`    | Kimi-K2.5                          | `moonshotai/Kimi-K2.5`                       |
| `KimiK3ForConditionalGeneration` [^15]| Kimi-K3                            | `moonshotai/Kimi-K3`                         |
| `KimiK31ForConditionalGeneration` [^28]| Kimi-K3.1-Pro                     | `moonshotai/Kimi-K3.1-Pro`, `nvidia/Kimi-K3.1-Pro-NVFP4` |
| `KimiLinearForCausalLM` [^15]        | Kimi-K3 (text decoder)             | `moonshotai/Kimi-K3`                         |
| `LagunaForCausalLM`                  | Laguna-XS                          | `poolside/laguna-XS.2`                       |
| `LiLiCorrDraftModel`                | [LiLiCorr draft model](../features/speculative-decoding.md#dflash) | Compatible checkpoint via `DFlashDecodingConfig.speculative_model` |
| `LlamaForCausalLM`                   | Llama 3.1, Llama 3, Llama 2, LLaMA | `meta-llama/Meta-Llama-3.1-70B`              |
| `Llama4ForConditionalGeneration`     | Llama 4                            | `meta-llama/Llama-4-Scout-17B-16E-Instruct`  |
| `MBartForConditionalGeneration`      | mBART                              | `facebook/mbart-large-50-many-to-one-mmt`    |
| `MiniCPMV4_6ForConditionalGeneration` [^14]| MiniCPM-V 4.6                    | `openbmb/MiniCPM-V-4.6`                      |
| `MiniMaxM3SparseForConditionalGeneration` [^12] [^39] | MiniMax-M3, MiniMax-M3.1-Flash (`SM107` only) | `MiniMaxAI/MiniMax-M3`, `MiniMaxAI/MiniMax-M3.1-Flash` |
| `Mistral5FlashForCausalLM` [^43]     | Mistral 5 Flash (text decoder)     | `mistralai/NemoChonk-Flash-422B-A24B-Preview` |
| `Mistral5FlashForConditionalGeneration` [^43] | Mistral 5 Flash           | `mistralai/NemoChonk-Flash-422B-A24B-Preview` |
| `MistralForCausalLM`                 | Mistral                            | `mistralai/Mistral-7B-v0.1`                  |
| `MistralLarge4ForCausalLM` [^32]     | Mistral Large 4                    | `mistralai/Mistral-Large-4-1T-A52B-NVFP4`    |
| `MixtralForCausalLM`                 | Mixtral                            | `mistralai/Mixtral-8x7B-v0.1`                |
| `MllamaForConditionalGeneration`     | Llama 3.2                          | `meta-llama/Llama-3.2-11B-Vision`            |
| `MuseSparkForConditionalGeneration` [^25] | Muse Spark Open                 | `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`        |
| `NemotronForCausalLM`                | Nemotron-3, Nemotron-4, Minitron   | `nvidia/Minitron-8B-Base`                    |
| `NemotronHForCausalLM`               | Nemotron-3-Nano, Nemotron-3-Super, Nemotron-3-Ultra, Nemotron-3.5-Lightning | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` |
| `NemotronH_Nano_Omni_Reasoning_V3`  | Nemotron-3-Nano-Omni               | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` |
| `NemotronH_Omni_Reasoning_V3` [^34] | Nemotron-3.5-Super-VL              | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`, `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |
| `NemotronNASForCausalLM`             | NemotronNAS                        | `nvidia/Llama-3_3-Nemotron-Super-49B-v1`     |
| `NemotronShortcutForCausalLM` [^37]  | Nemotron Shortcut                  | —                                          |
| `Phi3ForCausalLM` [^26]              | Phi-4                              | `microsoft/Phi-4`                            |
| `PplxDeciderForDecision` [^23]       | pplx-decider                       | `perplexity-ai/pplx-decider-v1.1-27b`        |
| `Qwen2ForCausalLM`                   | QwQ, Qwen2                         | `Qwen/Qwen2-7B-Instruct`                     |
| `Qwen2ForProcessRewardModel`         | Qwen2-based                        | `Qwen/Qwen2.5-Math-PRM-7B`                   |
| `Qwen2ForRewardModel`                | Qwen2-based                        | `Qwen/Qwen2.5-Math-RM-72B`                   |
| `Qwen3ForCausalLM`                   | Qwen3                              | `Qwen/Qwen3-8B`                              |
| `Qwen3ForTextEmbedding`              | Qwen3-Embedding                    | `Qwen/Qwen3-Embedding-8B`                    |
| `Qwen3ForTextReranking`              | Qwen3-Reranker                     | `Qwen/Qwen3-Reranker-8B`                     |
| `Qwen3MoeForCausalLM`                | Qwen3MoE                           | `Qwen/Qwen3-30B-A3B`                         |
| `Qwen3NextForCausalLM`               | Qwen3Next                          | `Qwen/Qwen3-Next-80B-A3B-Thinking`           |
| `Qwen3_5ForCausalLM`                 | Qwen3.8-27B, Qwen3.5 (text)        | `Qwen/Qwen3.5-27B`, `RadixArk/Qwen3.8-27B-NVFP4` |
| `Qwen3_5ForConditionalGeneration` [^38] | Qwen3.8-27B, Qwen3.5            | `Qwen/Qwen3.5-27B`, `RadixArk/Qwen3.8-27B-NVFP4` |
| `Qwen3_5MoeForCausalLM`              | Qwen3.8-MoE, Qwen3.5-MoE           | `Qwen/Qwen3.8-2.4T-A95B`, `Qwen/Qwen3.5-397B-A17B` |
| `Qwen4ExpForCausalLM`                | Qwen4-35B-A3B, Qwen3.8-Flash-Next (text) | `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `nvidia/Qwen4-35B-A3B-NVFP4`, `Qwen/Qwen3.8-Flash-Next` |
| `Qwen4ExpForConditionalGeneration` [^40] | Qwen4-35B-A3B, Qwen3.8-Flash-Next    | `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `nvidia/Qwen4-35B-A3B-NVFP4`, `Qwen/Qwen3.8-Flash-Next` |
| `Step3p7ForConditionalGeneration` [^8]| Step-3.7-Flash                    | `stepfun-ai/Step-3.7-Flash`                  |
| `T5ForConditionalGeneration`         | T5, Flan-T5, ByT5                  | `google/flan-t5-small`                       |
| `WhisperForConditionalGeneration`    | Whisper                            | `openai/whisper-large-v3`                    |

## Models Supported outside main branch

Some newly released models are first supported on a dedicated feature branch, with release
containers published from that branch, before the support is merged into `main`. The entries
below are temporary: each entry is removed once the model's support, including its deployment
guide, is fully merged into `main` and available in a regular release. Until then, use the
linked branch and container rather than `main`.

The linked containers are preview releases published from the side branch and are retained on
NGC for roughly two months. If a tag is no longer available, check the
[release tags page](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags)
for a newer tag published from the same branch, or build the container from the branch sources
following its [Docker guide](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docker/README.md).

No models are currently supported solely outside `main`.

## Model-Feature Support Matrix (Key Models)

Note: Support for other models may vary. Features marked "N/A" are not applicable to the model architecture.
This matrix covers language-only requests, including the text-decoder path of multimodal architectures. The multimodal
matrix below independently covers requests with actual image, video, or audio input, so a feature can have different
statuses for the same architecture in the two matrices.

| Model Architecture/Feature       | Overlap Scheduler | CUDA Graph | Attention Data Parallelism | Disaggregated Serving | Chunked Prefill | Speculative Decoding [^18] | Torch Sampler | KV Cache Reuse | Sliding Window Attention | Logits Post Processor | Guided Decoding |
| -------------------------------- | ----------------- | ---------- | -------------------------- | --------------------- | --------------- | -------------------------- | ------------- | -------------- | ------------------------ | --------------------- | --------------- |
| `BeamForCausalLM`                | Yes               | Yes (decode only) | No                         | No                    | Yes             | DFlash (DFlash2, greedy)   | Yes           | Yes            | Yes                      | Untested              | Untested        |
| `DeepseekV3ForCausalLM`          | Yes               | Yes        | Yes                        | Yes                   | Yes [^1]        | MTP                        | Yes           | Yes [^2]       | N/A                      | Yes                   | Yes             |
| `DeepseekV32ForCausalLM`         | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `GlmMoeDsaForCausalLM`           | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `Glm5NextForConditionalGeneration` [^20] | Yes       | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes [^19]      | N/A                      | Yes                   | Untested        |
| `DeepseekV4ForCausalLM` [^11]    | Yes               | Yes        | Yes                        | Untested              | Yes             | MTP                        | Yes           | Yes            | Yes                      | Yes                   | Yes             |
| `DeepseekV41ForCausalLM` [^24]   | Yes               | Yes        | Yes                        | Yes                   | Yes             | DSpark                     | Yes           | Yes            | Yes                      | Untested              | Untested        |
| `Glm4MoeForCausalLM`             | Yes               | Yes        | Yes                        | Untested              | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes [^16]       |
| `Inkling2ForConditionalGeneration` [^36] | No        | No         | No                         | No                    | No              | No                         | Yes           | No             | Yes                      | Untested              | Untested        |
| `Qwen3MoeForCausalLM`            | Yes               | Yes        | Yes                        | Yes                   | Yes             | EAGLE-3 (Linear, Dynamic)  | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `Qwen3NextForCausalLM` [^3]      | Yes               | Yes        | Yes                        | Untested              | Yes             | No                         | Yes           | Yes [^19]      | No                       | Yes                   | Yes             |
| `Qwen3_5MoeForCausalLM`          | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `Qwen4ExpForCausalLM`            | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `Llama4ForConditionalGeneration` | Yes               | Yes        | Yes                        | Yes                   | Yes             | EAGLE-3 (Linear, Dynamic)  | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `GptOssForCausalLM`              | Yes               | Yes        | Yes                        | Yes                   | Yes             | EAGLE-3 (Linear), DFlash   | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `KimiK3ForConditionalGeneration` [^15] [^17] | Yes               | Yes        | Yes                        | Yes                   | Yes             | DSpark                     | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `KimiK31ForConditionalGeneration` [^28] | Yes               | Yes        | Yes                        | Yes                   | Yes             | DFlash, DSpark [^35]       | Yes           | Yes            | N/A                      | Yes                   | Yes [^29]       |
| `ErgoForCausalLM` [^41]          | Yes               | Yes        | Yes                        | Untested              | Yes             | DSpark                     | Yes           | Yes            | Yes                      | Untested              | Untested        |
| `MuseSparkForConditionalGeneration` [^25] | Yes               | Yes        | Untested                   | Yes                   | Yes             | DFlash                     | Yes           | Yes            | Yes                      | Untested              | Yes             |
| `NemotronHForCausalLM`           | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes            | N/A                      | Yes                   | Yes             |
| `NemotronShortcutForCausalLM` [^37] | Yes            | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes [^19]      | N/A                      | Yes                   | Yes             |
| `Gemma4ForConditionalGeneration` | Yes                | Yes        | Yes                        | No                    | Yes             | MTP                        | Yes           | No             | Yes                      | Yes                   | Yes             |
| `Gemma4UnifiedForConditionalGeneration` | Yes                | Yes        | Yes                        | No                    | Yes             | No                         | Yes           | No             | Yes                      | Yes                   | Yes             |
| `Step3p7ForConditionalGeneration`| Yes               | Yes        | Yes                        | Untested              | Untested        | MTP                        | Yes           | No             | Yes                      | Yes                   | Yes             |
| `MiniMaxM3SparseForConditionalGeneration` (MiniMax-M3) [^12] | Yes | Yes | Yes | Yes | Yes | EAGLE-3 (Linear) | Yes | Yes [^27] | N/A | Yes | Yes |
| `MiniMaxM3SparseForConditionalGeneration` (MiniMax-M3.1-Flash) [^39] | Yes | Yes | Yes | Yes [^21] | Yes [^21] | DSpark [^21] | Yes [^39] | Yes [^27] | N/A | Untested | Untested |
| `MistralLarge4ForCausalLM` [^32] | Yes               | Yes        | Yes                        | Yes [^33]             | Yes             | DSpark                     | Yes           | Yes            | N/A                      | Untested              | Yes             |
| `Mistral5FlashForCausalLM` [^43] | Yes               | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes [^19]      | N/A                      | Untested              | Yes             |
| `Mistral5FlashForConditionalGeneration` [^43] | Yes  | Yes        | Yes                        | Yes                   | Yes             | MTP                        | Yes           | Yes [^19]      | N/A                      | Untested              | Yes             |

[^1]: Chunked Prefill for MLA can only be enabled on SM90/SM100/SM103/SM107/SM120.
[^2]: KV cache reuse for MLA can only be enabled on SM90/SM100/SM103/SM107/SM120/SM121 and in BF16/FP8 KV cache dtype.
[^3]: Qwen3-Next-80B-A3B exhibits relatively low accuracy on the SciCode-AA-v2 benchmark.
[^8]: Supports text and image inputs. The vision tower runs in BF16 even when the text decoder is quantized (FP8 block-scale or NVFP4). The text decoder is also usable standalone (text-only) via the `Step3p5ForCausalLM` architecture.
[^9]: Audio modality only supported on E2B/E4B variants.
[^10]: Audio requires a checkpoint with a `sound_config` and is supported only on the full (non-disaggregated) model path, not the EPD disaggregated path.
[^11]: DeepSeek-V4 is only supported on Blackwell GPUs (`SM100+`). See the [DeepSeek-V4 example README](source:examples/models/core/deepseek_v4/README.md) for setup and parallelism.
[^12]: MiniMax-M3 supports text, image, and video inputs over the block-sparse attention path. The published MXFP8 checkpoint is dequantized on load so the runtime sees an effectively BF16 model, and the text decoder is also usable standalone (text-only) via `MiniMaxM3SparseForCausalLM`. On `SM103` (GB300, TP4/TP8) and `SM107` (Rubin, TP2/TP4/TP8), MiniMax-M3 NVFP4 checkpoints are served by Modeling V2 targets (`minimax_m3`); see the [MiniMax-M3 deployment guide](../deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md). MTP is not supported on the sparse-attention path in this release.
[^13]: Cosmos3-Nano and Cosmos3-Super Reasoner checkpoints use `Cosmos3ForConditionalGeneration`. Cosmos3-Edge Reasoner uses `Cosmos3EdgeForConditionalGeneration` (SigLIP2 vision encoder, 4608-11520-2048 projector, dense ReLU-squared decoder, interleaved mRoPE) and is BF16. For text, image, and video requests, see the [Reasoner serving examples](source:examples/models/core/cosmos3/README.md), including static-FP8 Nano and Super. The same Cosmos 3 checkpoints also support visual generation through the VisualGen API. See [Visual Generation Models](#visual-generation-models).
[^14]: Requires `transformers>=5.7.0`: MiniCPM-V 4.6 was upstreamed into transformers as a native model type (`minicpmv4_6`) and the checkpoint ships no remote code (`auto_map`) to fall back on. The Qwen3.5-hybrid text tower runs in BF16. Image, video, and text inputs are supported in this release (video reuses the same NaViT-packed vision path as image via `MiniCPMV4_6InputProcessor`).
[^15]: Kimi K3 is supported on NVIDIA Blackwell (`SM100` family) and Rubin (`SM107`, NVFP4 Modeling V2 text-only targets with DSpark and NVFP4 KV cache) GPUs; see the [Kimi K3 deployment guide](../deployment-guide/deployment-guide-for-kimi-k3-on-trtllm.md). Which recipes fit is set by the attention layout rather than by the GPU count: DEP16 (`enable_attention_dp: true`) replicates the BF16 non-expert weights on every rank (114 GB) on top of the MXFP4 routed experts at 16-way expert parallelism (90 GB), needing 210 GB per rank, so it requires GB300-class per-GPU memory. TEP16 (`enable_attention_dp: false`) shards those non-expert weights instead and needs 115 GB per rank; it is validated end-to-end on GB200 (`SM100`) at 16 GPUs. On B200 (`SM100`), kernel and module support is functional and covered by CI. Note that the FP8 weight-read path (TRTLLM-14765) does not relax the DEP16 requirement: the conversion runs after the weights are already resident in BF16, so it lowers the steady-state footprint but not the load-time peak.
[^16]: Guided decoding for `Glm4MoeForCausalLM` is currently supported only with the `xgrammar` backend; `llguidance` is not working.
[^17]: Kimi K3 has no MTP or EAGLE-3 head, and its DSpark checkpoints are not compatible with plain `DFlash`. Speculators-format DSpark checkpoints require `aux_hidden_state_layer_ids` to be a nonempty list of positive integers; booleans, floats and strings are rejected rather than coerced.
[^18]: NGram and standalone Suffix Automaton (SA) use model-free drafting on the PyTorch backend, so they are not listed in individual entries. This does not imply universal end-to-end support: compatibility depends on each model's multi-token verification and cache-management paths and may be untested or explicitly restricted.
[^19]: KV cache reuse for hybrid recurrent-attention models requires an explicit recurrent-state snapshot policy, such as `kv_cache_config.mamba_state_config.periodic_snapshot_interval`; the model default disables reuse when no snapshot policy is configured.
[^20]: Supports text, image, and video inputs, MTP (including with attention data parallelism), and FP8 KV cache. Image and video inputs require `transformers==5.17.0`. For text-only serving on the built-in path with the bundled Transformers version, set `disable_mm_encoder: true`. Beam search is not supported. See the [GLM-5.3-Flash deployment guide](../deployment-guide/deployment-guide-for-glm-5.3-flash-on-trtllm.md) for setup and feature-specific requirements.
[^21]: MiniMax-M3.1-Flash ships a standalone DSpark drafter in its `dspark/` directory (architecture `DSparkMiniMaxDraftModel`, requiring the `TRTLLM` attention backend). Load it with `speculative_config: {decoding_type: DSpark, speculative_model: <checkpoint>/dspark, max_draft_len: 7}` (the drafter's block size is 7 and `max_draft_len` must match it). Because the DSpark drafter uses a sliding-window draft pool, enabling chunked prefill or serving on disaggregated generation workers requires a host KV cache (the curated throughput YAML keeps chunked prefill off). Keep KV cache block reuse enabled (the default): with `kv_cache_config.enable_block_reuse: false`, or on a disaggregated generation server, prompts of about 131k tokens or more fail with `Draft KV cache context resize failed`.
[^22]: Text input only. The image and audio tokenizers of the checkpoint are not run, and the model generates only text tokens.
[^23]: Text-only decision model. `trtllm-serve embeddings` detects the native checkpoint and selects the FlashInfer attention backend automatically. Python `LLM.encode` callers must set `model_kwargs.architectures` to `[PplxDeciderForDecision]`. The embedding vector contains the 255 raw decision logits. The [decision endpoints](../features/decisions.md) apply the checkpoint temperature and normalize over the requested candidates.
[^24]: DeepSeek-V4.1 uses CSA2 sparse attention; see [DeepSeek-V4.1 CSA2](../features/sparse-attention.md#deepseek-v41-csa2). For the built-in path, checkpoints with candidate-consumer layers, including the released one, run only on SM100-family GPUs with a DeepGEMM build that includes the sparse MQA-logits kernels (otherwise model construction fails), while checkpoints without such layers can also use the SM90 and SM120/SM121 attention routes. On `SM120` (4× RTX PRO 6000 on one node), Modeling V2 additionally supports the native MXFP4 `DeepSeek-V4.1-Flash` checkpoint (text-only, with `disable_mm_encoder: true` for vision-bearing checkpoints, without speculative decoding) using attention TP4, CUTLASS W4A8 MoE TP2×EP2, and an FP8 KV cache with 128-token blocks. The Engram tables live in pinned host memory, placed on a GPU's host NUMA node when the GPUs report one. When that node lacks free memory, model loading evicts the node's page cache, which every process on the node loses, and retries. Set `TRTLLM_ENGRAM_EVICT_PAGE_CACHE=0` to skip the eviction; such a node's tables then fall back to host memory that can span NUMA nodes, which can slow lookups. Node-shared Engram tables cannot be refit in place under captured CUDA graphs (importers map them read-only and share them across processes on the node), so weight-update calls reject them up front; set `TRTLLM_ENGRAM_DISABLE_NODE_SHARE=1` before loading to allocate private refittable tables (costs one pinned host copy per process, about 98 GB per FP8 table). In the built-in `DeepseekV41ForCausalLM` implementation (the default Flash-NVFP4 `modeling_v2` DEP2 target uses NCCL and does not read this setting), on SM103 (`GB300`) EP=2/TP=2 attention-DP deployments with verified NVLink P2P and >16 GiB allocated KV cache per rank, Engram context-overlap hash gathers (when the busiest rank has >2,048 tokens and the per-rank hash tensor fits in the capped slot, returning a copied tensor) and direct packed-row lookups (when the busiest rank has >2,048 and <=min(`max_num_tokens`, 32,768) tokens, borrowing the peer receive slot until projection completes; other batch sizes fall back to NCCL) default to an NVLink-5 P2P path (up to 428 MiB payload / 432 MiB IPC-rounded per rank at 32,768 tokens for the 24-head geometry, scaled down proportionally with `max_num_tokens` — e.g., ~52 MiB/rank at 4,096 tokens — with a 300 s bounded spin timeout that traps on peer failure). Set `TRTLLM_ENGRAM_EP2_P2P=0` identically on all ranks to fall back to standard NCCL; invalid or mismatched settings across ranks fail fast at startup.
[^25]: Muse Spark Open is supported on NVIDIA Blackwell GPUs (`SM100` family); the validated deployment is TP4/EP4 on one 4-GPU GB300 NVL node — see the [Muse Spark Open deployment guide](../deployment-guide/deployment-guide-for-musespark-open-on-trtllm.md). Supports text, image, video, and audio inputs. On `SM103`, chunked prefill and KV cache reuse require the FP8 KV cache dtype (head-dimension-64 paged-context FMHA constraint); disaggregated serving runs only on the NIXL cache-transceiver backend with the Python transceiver runtime and, on GB300 (aarch64), requires `UCX_TLS=cuda_copy,cuda_ipc,sm,self,tcp` in the server environment. Speculative decoding uses a DFlash2 drafter ([`nvidia/Muse-Spark-Open-816B-A42B-DFlash2`](https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2)).
[^26]: The 128k-context Phi-3 and Phi-3.5 checkpoints, Phi-4-mini and Phi-4-multimodal use LongRoPE. The scaling factors are chosen once at load for all requests, so within one server a request's KV cache never mixes the two sets: the long-context factors when `max_seq_len` is not set or is larger than `original_max_position_embeddings` (4096), the short factors otherwise. The long factors lower accuracy on short requests. If no request needs more than 4096 tokens, set `max_seq_len` to 4096 or less, for example `trtllm-serve <model> --max_seq_len 4096`. In disaggregated serving each server makes this choice from its own `max_seq_len`, so keep the context and generation servers on the same side of 4096.
[^27]: Reuse covers received prompt blocks on MSA generation workers of a text-only disaggregated deployment with KV cache manager V2, including with sparse KV cache offload; an offloading worker does not publish its generated history. Keep generation-side reuse disabled when serving image or video inputs. See the [MiniMax-M3 deployment guide](../deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md#feature-support-notes).
[^28]: Kimi K3.1 Pro runs only through modeling_v2 (`modeling_v2: auto` or `require`); it has no built-in implementation to fall back to. It is supported on NVIDIA Blackwell `SM103` (GB300, B300) and `SM107` GPUs. `moonshotai/Kimi-K3.1-Pro` ships the routed experts in MXFP4 (attention, shared experts and vision tower in BF16). `nvidia/Kimi-K3.1-Pro-NVFP4` ships them in NVFP4, with MXFP8 shared experts and KDA projections; it serves aggregated, disaggregated and Helix context-parallel deployments on `SM103` and `SM107`, with the `CUTEDSL` MoE backend, an FP8 KV cache and FP8 index keys, and the DFlash2 drafter's context in BF16. Neither checkpoint needs an additional quantization step. See the [Kimi K3.1 Pro deployment guide](../deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md).
[^29]: Validated with `guided_decoding_backend: xgrammar` for tool calls constrained with structural tags (`tool_choice` `required`, named, or `auto` with `TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR=1`, which defaults omitted `strict` to `true` on `auto` unless `strict: false`) and for `response_format` JSON output (`json_object`, and `json_schema` strict or not).
[^32]: Mistral Large 4 runs on NVIDIA Blackwell (`SM103`, GB300) and Rubin (`SM107`, VR200) GPUs from the NVFP4 checkpoint in the Mistral format (`checkpoint_format: mistral`); the FP8 checkpoint and the Hugging Face format are not supported. The architecture name is the one TensorRT LLM assigns when it reads the checkpoint's `params.json`. It is served by modeling_v2 targets for tensor-parallel attention with expert-parallel experts, attention data parallelism with expert-parallel experts, and tensor parallelism, each on 4 GPUs or on 8 GPUs over two nodes, with contexts of up to 1,048,576 tokens. Speculative decoding uses the DSpark draft in the checkpoint (3 draft tokens). See the [Mistral Large 4 deployment guide](../deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md).
[^33]: Validated for one TEP4 context server and one TEP4 generation server at a 32K-token context, without speculative decoding.
[^34]: Nemotron 3.5 Super VL accepts text, images, and video and generates text. It does not accept audio despite the `Omni` architecture name. See the [TensorRT-LLM deployment cookbook](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/usage-cookbook/Nemotron-3.5-Super-VL/trtllm_cookbook.ipynb) for configuration and inference examples.
[^35]: DSpark on Kimi K3.1 Pro runs on the MXFP4 checkpoint's general modeling_v2 target with a standalone GQA DSpark drafter that decodes with a causal sliding window (for example `Inferact/Kimi-K3.1-Pro-DSpark`), including disaggregated and Helix generation servers; the drafter's confidence head is not used. See the [Kimi K3.1 Pro deployment guide](../deployment-guide/deployment-guide-for-kimi-k3.1-pro-on-trtllm.md#dspark-speculative-decoding).
[^36]: Inkling 2 runs as a Modeling V2 target on NVIDIA `SM103` GPUs (validated on GB300; B300 is accepted but not validated) with attention TP4 and MoE EP4 on one 4-GPU tray (`tensor_parallel_size: 4`, `moe_expert_parallel_size: 4`), for the released checkpoint (NVFP4 experts in layers 0-39, MXFP8 in 40-47), text input only. The baseline runs eagerly: set `cuda_graph_config: null`, `disable_overlap_scheduler: true`, `enable_chunked_prefill: false`, `kv_cache_config.enable_block_reuse: false` and an explicit `max_seq_len` of at most 262144. Beam search, LoRA, `torch_compile_config` and prefill CUDA graphs are not supported, and other deployments are refused with the reason. Use `--reasoning_parser inkling` and `--tool_parser inkling` with `trtllm-serve`; see the [Inkling-2-Small deployment guide](../deployment-guide/deployment-guide-for-inkling-2-small-on-trtllm.md).
[^37]: Nemotron Shortcut runs only through `modeling_v2` (`modeling_v2: auto` or `require`, with no Modeling V1 fallback) on `SM90`, `SM100`, `SM103`, and `SM107`. `SM100`, `SM103`, and `SM107` run MXFP8 and NVFP4. BF16 runs on 4× `SM103`/`SM107` (>= 256 GiB per GPU), 2×4 `SM100`/`SM103`, and 1×8 `SM103`. Single-node `SM90` BF16 (8 GPUs, attention TP8) and 4-GPU MXFP8/NVFP4 require at least 100 GiB per GPU (H200). On `SM90` GPUs under 100 GiB (such as 80 GiB H100), MXFP8/NVFP4 require 8 GPUs and BF16 runs as 2×8 `PP2 × TP8`. `SM90` defaults set `kv_cache_config.free_gpu_memory_fraction: 0.6`, and disable CUDA graphs (`cuda_graph_config: null`) for BF16 `PP2 × TP8` and `<100 GiB` MXFP8 attention-DP8. Explicit `kv_cache_config.free_gpu_memory_fraction` and `cuda_graph_config` values override these defaults. Nemotron Shortcut supports text, image, and video inputs, KV cache reuse, and disaggregated serving. One-model MTP runs on `PP1` deployments, and LoRA requires attention TP. Static EPLB runs on `SM90`, `SM100`, `SM103`, and `SM107`; online EPLB requires selected MXFP8 or NVFP4 layouts on `SM100` or `SM103`. Image and video inputs require `opencv-python-headless`. Text deployments and single-stage (`pp_size == 1`) multimodal deployments support `prefill_cuda_graph_backend: breakable`; set `prefill_cuda_graph_backend: disabled` to run eager prefill. Routing refuses `breakable` with enabled multimodal encoders when `pp_size > 1`, and with online EPLB, LoRA, or `FORCE_DETERMINISTIC=1`.
[^38]: On `SM120` (TP1), the `qwen3_5` modeling_v2 target claims the ModelOpt `MIXED_PRECISION` `Qwen3.8-27B-NVFP4` checkpoint with `kv_cache_config.mamba_ssm_cache_dtype: int8` for text-only serving; set `modeling_v2: off` and a non-`int8` recurrent-state dtype for image/video inputs or built-in numerics. See the [Qwen3.8 / Qwen3.5 deployment guide](../deployment-guide/deployment-guide-for-qwen3.8-qwen3.5-on-trtllm.md#qwen38-27b-nvfp4-on-rtx-pro-6000-blackwell).
[^39]: MiniMax-M3.1-Flash is supported on NVIDIA Rubin (`SM107`) only through Modeling V2 text-only targets (`TP2`/`TP4`/`TP8`, `DEP`, and disaggregated context workers `TP2ctx`/`DEP2ctx`); routing declines it on `SM103` (GB300). With DSpark enabled, sampling runs inside the draft loop. See [Serving MiniMax-M3.1-Flash](../deployment-guide/deployment-guide-for-minimax-m3-on-trtllm.md#serving-minimax-m31-flash) in the MiniMax-M3 deployment guide.
[^40]: Supports Qwen4-35B-A3B (`model_type: qwen4_moe`, BF16, block-scaled FP8, and NVFP4) and Qwen3.8-Flash-Next (`model_type: qwen4_exp`, BF16, block-scaled FP8, and NVFP4). See the [Qwen4-35B-A3B and Qwen3.8-Flash-Next deployment guide](../deployment-guide/deployment-guide-for-qwen4-35b-a3b-qwen3.8-flash-next-on-trtllm.md) for GPU-specific configurations and feature support.

[^41]: Amazon Ergo requires Modeling V2 (`modeling_v2: auto` or `require`) and NVIDIA Blackwell SM103 (GB300 or B300). Use the MXFP4 checkpoint `Amazon-FMR/Ergo` with BF16 or FP8 KV. Set `--tp_size N --ep_size N` to distribute experts across all ranks. `--tp_size N` alone is not supported. Attention TP supports 4 or 8 ranks, plus 16 for aggregate DSpark with mixed KV. Attention DP (`--enable_attention_dp`) supports 4, 8 or 16 ranks. Multi-node attention TP requires one NVLink domain. For TP8 on two GB300 trays or TP16 on four trays, set `max_num_tokens` to at most 65,408. Enable `enable_chunked_prefill` for longer prompts in those layouts. For DSpark, use `Amazon-FMR/Ergo-dspark` and `max_draft_len: 8`. Targets with BF16 or mixed KV require unquantized BF16 draft weights and BF16 draft KV. Set `max_batch_size` below 2,048 to limit drafter scratch memory. The tested value is 32 at TP4. Use `prefill_cuda_graph_backend: disabled` unless the deployment supports breakable prefill. Standalone DSpark supports breakable prefill with BF16 KV at TP8 on two GB300 trays. `TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8` enables [mixed global KV storage](source:tensorrt_llm/_torch/modeling_v2/models/ergo/README.md#global-target-kv-storage-for-aggregate-dspark). Aggregate DSpark with mixed KV requires breakable prefill at TP4, two-tray TP8 or four-tray TP16. [Disaggregated workers](source:tensorrt_llm/_torch/modeling_v2/models/ergo/README.md#load-time-cache-policy-for-disaggregated-workers) with mixed KV support TP4 or DP8 prefill and TP8 or DP16 generation. Only TP4 prefill uses breakable graphs. Even with `FORCE_DETERMINISTIC=1`, greedy output can depend on other requests in the batch. Batch composition can change prefill and decode kernels, replica routing and BF16 rounding. Chat serving uses the `ergo` reasoning and tool parsers. `--reasoning_parser auto --tool_parser auto` selects them for a local checkpoint directory. Otherwise pass `ergo` for both. A named `tool_choice` disables reasoning regardless of the requested `enable_thinking` value. The server rejects `thinking_token_budget` and Anthropic Messages requests with `thinking.budget_tokens`. Send `thinking` as `adaptive` instead.

[^43]: Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) runs only through Modeling V2 (`modeling_v2: auto` or `require`; no Modeling V1 fallback) on NVIDIA Blackwell (`SM100`, `SM103`) and Rubin (`SM107`) GPUs. Routing selects dedicated `SM103` TEP (`mxfp4__sm_103__tep`, attention-TP) and DEP (`mxfp4__sm_103__dep`, attention-DP + EP) targets on `B300`/`GB300`, and the default target (`mxfp4__sm_10x__default`) on `SM100` (`B200`/`GB200`) and `SM107`. Load the MXFP4 routed-expert checkpoint in Mistral-native format (`checkpoint_format: mistral`); Hugging Face format is not supported. Attention, GDP recurrent mixers, shared experts, and the Pixtral vision tower run in BF16. Minimum world size is 4 GPUs on `SM100` and `<240 GiB` `SM107`, or 2 GPUs on `SM103` and `>=240 GiB` `SM107`. Supported deployments cover 2-, 4-, and 8-GPU TP, TEP, and DEP layouts (plus 16-GPU DEP16 and host/disk KV cache offload on `SM103`) with contexts up to 1,048,576 tokens. Supports BF16 (`auto`) and 528-B FP8 (`fp8` / `fp8_ds_mla`) KV caches (NVFP4 KV cache is not supported), FP32 GDP recurrent states, repeated one-model MTP drafting, and guided decoding with `xgrammar` and `llguidance` (including native Mistral tool calls). Disaggregated serving uses the NIXL cache transceiver with the Python transceiver runtime and supports text, CTX-encoded image prefill-to-decode, and asymmetric `TEP -> DEP` MTP deployments; standalone 3-stage EPD (`mm_encoder_only: true`) is not supported. Text-only serving uses `Mistral5FlashForCausalLM` (or `disable_mm_encoder: true`).

# Encoder-Decoder Feature Support Matrix (PyTorch Backend)

The following capabilities apply to the supported encoder-decoder architectures. For configuration guidance and
limitations, see [Use encoder-decoder models with the PyTorch backend](./encoder-decoder.md).

| Model Architecture/Feature | Overlap Scheduler | Decoder CUDA Graph | Encoder CUDA Graph | KV Cache Manager V1 | KV Cache Manager V2 | Beam Search | Tensor Parallelism | Pipeline Parallelism | Chunked Prefill |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `BartForConditionalGeneration` | Yes | Yes (except FP32) | Yes | Yes | Yes (single beam) | Yes (V1 only) | Yes | No | No (encoder phase) |
| `MBartForConditionalGeneration` | Yes | Yes (except FP32) | Yes | Yes | Yes (single beam) | Yes (V1 only) | Yes | No | No (encoder phase) |
| `T5ForConditionalGeneration` | Yes | Yes (except FP32) | Yes | Yes | Yes (single beam) | Yes (V1 only) | Yes | No | No (encoder phase) |
| `WhisperForConditionalGeneration` | Yes | Yes (except FP32) | No (feature inputs) | Yes | Yes (single beam) | Yes (V1 only) | Yes | No | No (encoder phase) |

Decoder CUDA graphs support greedy and beam-search decoding with KV cache manager V1 and single-beam decoding with
V2. Encoder CUDA graphs support the token-input BART, mBART, and T5 families; Whisper's feature-driven audio encoder
runs eagerly. Use the `TRTLLM` attention backend for encoder-decoder models; tensor parallelism also requires attention
head counts divisible by the tensor parallel size. Chunked prefill is not supported for the encoder phase, so the
complete encoder input must fit in the iteration token budget.

# Multimodal Feature Support Matrix (PyTorch Backend)

Entries in this matrix require a request with at least one listed non-language modality; language-only test evidence is
not used to mark a feature as supported here.

| Model Architecture/Feature           | Overlap Scheduler | CUDA Graph | Chunked Prefill | Torch Sampler | KV Cache Reuse | Logits Post Processor | EPD Disaggregated Serving | Encoder TP [^30] | Encoder DP [^30] | Modality  |
| ------------------------------------ | ----------------- | ---------- | --------------- | ------------- | -------------- | --------------------- | ------------------------- | ---------------- | ---------------- | --------- |
| `DeepseekV41ForConditionalGeneration` [^24] | Yes        | Yes        | Yes             | Yes           | Untested       | Untested              | No                        | No | No | L + I     |
| `Exaone4_5_ForConditionalGeneration` [^42] | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | No                        | Untested | Untested | L + I + V |
| `Gemma3ForConditionalGeneration` [^40] | Yes               | Yes        | No              | Yes           | No             | Yes                   | No                        | No | No | L + I     |
| `Gemma4ForConditionalGeneration`     | Yes                | Yes        | Yes             | Yes           | No             | Yes                   | No                        | Yes (vision) [^31] | Yes (vision) | L + I + V + A [^9] |
| `Gemma4UnifiedForConditionalGeneration` | Yes                | Yes        | Untested        | Yes           | No             | Yes                   | No                        | Replicated [^31] | Untested | L + I + A |
| `Glm5NextForConditionalGeneration` [^20] | Yes           | Yes        | Yes             | Yes           | Untested       | Untested              | Untested                  | No | No | L + I + V |
| `HCXVisionForCausalLM`               | Yes               | Yes        | No              | Yes           | Yes            | Yes                   | No                        | No | No | L + I     |
| `LlavaLlamaModel (VILA)`             | Yes               | Yes        | No              | Yes           | No             | Yes                   | No                        | No | No | L + I + V |
| `LlavaNextForConditionalGeneration`  | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | Yes                       | No | No | L + I     |
| `Llama4ForConditionalGeneration`     | Yes               | Yes        | No              | Yes           | No             | Yes                   | No                        | No | No | L + I     |
| `MiniCPMV4_6ForConditionalGeneration` [^14] | Yes               | Untested   | Untested        | Yes           | Untested       | Untested              | No                        | No | No | L + I + V |
| `Mistral3ForConditionalGeneration`   | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | No                        | Untested | Untested | L + I     |
| `NemotronH_Nano_VL_V2`               | Yes               | Yes        | Yes             | Yes           | N/A            | Yes                   | Yes                       | No | No | L + I + V + A [^10] |
| `NemotronShortcutForCausalLM` [^37]  | Yes               | Untested   | Untested        | Yes           | Untested       | Untested              | No                        | No | No | L + I + V |
| `Phi4MMForCausalLM` [^26]            | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | No                        | No | No | L + I + A |
| `Qwen2VLForConditionalGeneration`    | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | No                        | Replicated [^31] | Untested | L + I + V |
| `Qwen2_5_VLForConditionalGeneration` | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | Yes                       | Yes | Yes | L + I + V |
| `Qwen3VLForConditionalGeneration`    | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | Yes                       | Yes | Yes | L + I + V |
| `Qwen3VLMoeForConditionalGeneration` | Yes               | Yes        | Yes             | Yes           | Yes            | Yes                   | Yes                       | Untested | Untested | L + I + V |
| `Step3p7ForConditionalGeneration`    | Yes               | Yes        | Untested        | Yes           | Untested       | Yes                   | Untested                  | No | No | L + I     |
| `MiniMaxM3SparseForConditionalGeneration` (MiniMax-M3) [^12] | Yes | Yes | Untested | Yes | No | Yes | Untested | No | No | L + I + V |
| `MuseSparkForConditionalGeneration` [^25] | Yes               | Yes        | Yes             | Yes           | Yes            | Untested              | Untested                  | No | No | L + I + V + A |
| `Cosmos3ForConditionalGeneration` [^13] | Yes               | Yes        | Yes             | Yes           | Yes            | Untested              | Untested                  | Untested | Untested | L + I + V |
| `Cosmos3EdgeForConditionalGeneration` [^13] | Yes               | Yes        | Untested        | Yes           | Untested       | Untested              | Untested                  | Untested | Untested | L + I + V |
| `Qwen3_5ForConditionalGeneration`    | Yes               | Yes        | Untested        | Yes           | No             | Untested              | Yes                       | Untested | Untested | L + I + V |
| `Qwen3_5MoeForConditionalGeneration` | Yes               | Yes        | Untested        | Yes           | No             | Untested              | Yes                       | Untested | Untested | L + I + V |
| `Qwen4ExpForConditionalGeneration` [^40] | Yes          | Yes        | Yes             | Yes           | No             | Yes                   | No                        | Untested | Untested | L + I + V |
| `KimiK3ForConditionalGeneration` [^15] | Yes               | Yes        | Yes             | Yes           | Untested       | Untested              | No                        | No | No | L + I     |
| `KimiK31ForConditionalGeneration`    | Yes               | Yes        | Yes             | Yes           | Untested       | Yes                   | No                        | No | No | L + I     |
| `MistralLarge4ForCausalLM` [^32]     | Yes               | Yes        | Yes             | Yes           | Yes            | Untested              | Untested                  | No | No | L + I     |
| `Mistral5FlashForConditionalGeneration` [^43] | Yes      | Yes        | Yes             | Yes           | Yes            | Untested              | No                        | No | No | L + I     |

[^30]: The encoder TP and DP columns apply when `multimodal_config.encoder_data_parallel_size` is set. `No` means the model does not support the option. `Untested` marks integrated modes that still need a GPU check with multimodal requests. Qwen2.5-VL-7B, Qwen3-VL-8B, and Gemma4-E4B were checked with four images on TP4. Qwen2.5-VL checkpoint coverage used LLM attention DP off. Both two and four encoder replicas produced the same four greedy output tokens as the default. See [multimodal encoder parallelism](../features/parallel-strategy.md#multimodal-encoders) for configuration and restrictions.
[^31]: Gemma4 vision shards weights within each replica. Gemma4 audio, Gemma4 Unified front ends, and the Hugging Face Qwen2-VL vision tower run replicated within a replica, including when the replica has multiple TP ranks.
[^40]: `FLASHINFER` is the default attention backend and the only one this model accepts. For image requests, keep `enable_chunked_prefill=False` and KV cache block reuse disabled. For image benchmarks with `trtllm-bench throughput`, pass `--disable_chunked_context`. Block reuse is off by default, and text-only deployments can enable it with `kv_cache_config.enable_block_reuse=True`.
[^42]: Image and video inputs require `transformers>=5.8`, the first release with the EXAONE 4.5 processor. On an earlier version a request with an image or a video is rejected, and text requests are served.

Note:
- L: Language
- I: Image
- V: Video
- A: Audio

## Multimodal Encoder Optimizations

The following optimizations are available to models that implement
`MultimodalModelMixin`.

### Encoder CUDA graphs

For encoders with CUDA graph support, set a maximum batch size in the model's
modality configuration. For example, pass this YAML through `trtllm-serve --config`:

```yaml
multimodal_config:
  encoder_cuda_graph:
    vision:
      max_batch_size: 8
```

The encoder adapter automatically generates capture shapes for batch sizes 1 through 8,
within `encoder_max_num_tokens` (or `max_num_tokens` when unset). Use the optional
per-modality `max_num_tokens` to limit capture memory and startup work. Batch size counts
independent encoder contexts: images, video frame groups, or audio chunks as defined by
the encoder. It does not count concurrent API requests or the scheduler's atomic items.
Larger or unsupported shapes fall back to eager execution. Graphs remain disabled by default.

Each supported tower reads its own modality entry. An audio adapter uses the same settings,
with its own shape, mask, and output rules:

```yaml
multimodal_config:
  encoder_cuda_graph:
    vision:
      max_batch_size: 8
    audio:
      max_batch_size: 4
      max_num_tokens: 2048
```

The second example requires a model with graph-enabled vision and audio towers. The current
production integrations are Qwen3-VL and related Qwen vision encoders, RADIO (`vision`), and
GLM5-Next (`image` instead of `vision`). The shared audio adapter interface is available,
but production audio towers still need an implementation and model validation. Requesting an
unsupported modality fails before any graphs are captured.

Advanced users can supply `buckets: [[256, 1], [512, 2]]` instead of `max_batch_size`
and `max_num_tokens`. Each pair specifies total real encoder tokens and an exact context count.
Automatic shapes use per-context capacities starting at 256 tokens (or the available budget
when smaller), doubling up to each batch size's token budget. Adapters can override these
shapes for additional alignment constraints. Padded replay is enabled by default; disabling it
requires an exact token-count match. Encoder graphs and encoder side-stream prefetch are
mutually exclusive.

### Side streams and embeddings cache

| Model Architecture | Multimodal Encoder Side Stream | Multimodal Embeddings Cache |
| ------------------ | ------------------------------ | --------------------------- |
| `Gemma4ForConditionalGeneration` | Yes | Yes |
| `Gemma4UnifiedForConditionalGeneration` | Yes | Yes |
| `Mistral3ForConditionalGeneration` | Yes | Yes |
| `Mistral5FlashForConditionalGeneration` [^43] | Untested | Yes |
| `Qwen3VLForConditionalGeneration` | Yes | Yes |
| `Qwen3VLMoeForConditionalGeneration` | Yes | Yes |
| `Qwen3_5ForConditionalGeneration` | Yes | Yes |
| `Qwen3_5MoeForConditionalGeneration` | Yes | Yes |

- **Multimodal encoder side stream** prefetches encoder work for pending requests on a separate
  CUDA stream, allowing it to overlap with work on the main stream. Set
  `multimodal_config.encoder_side_stream_max_ahead` to a positive value to enable it; the value
  limits the number of prefetched requests that can be ahead of admission. This option is mutually
  exclusive with `multimodal_config.encoder_cuda_graph` and can increase peak GPU memory use. It
  can be combined with the multimodal embeddings cache so side-stream cache hits skip encoder work
  and misses populate the cache.
- **Multimodal embeddings cache** is a per-model, cross-request LRU cache of encoder embeddings,
  stored per multimodal item. Set `multimodal_config.encoder_cache_max_bytes` to its capacity (for
  example, `"512MiB"`), or `0` to disable cross-request reuse. The capacity applies per rank; ranks
  do not share a cache.
  - On the inline encoder path, a request whose items all hit the cache skips the encoder, and a
    partially cached request encodes only its missing items. Mixed-modality requests are cached
    per item. When combined with side-stream prefetch, peak memory is the cache capacity plus any
    in-flight prefetched encoder inputs and outputs.
  - Models with item-level encoder scheduling use the item path unless
    `multimodal_config.encoder_scheduling_policy` is `DISABLED`. Cached items are reused before
    encoder work is selected, so they use none of the per-iteration encoder item or token budget.
    Only missing items are encoded, mixed-modality requests are cached per item, and newly encoded
    items populate the cache for later requests. With KV cache manager V2, items covered by confirmed
    KV reuse are not encoded. With chunked prefill, each chunk waits only for its required items
    and releases encoder outputs after use. KV cache manager V1 keeps whole-request encoder
    scheduling. The cache is never smaller than the output of one encoder iteration, even when
    `encoder_cache_max_bytes` is `0`. Item scheduling does not
    support side-stream prefetch or pipeline parallelism yet. With `pipeline_parallel_size > 1`,
    the `DEFAULT` policy, explicit or unset, logs a warning and falls back to the inline path, and
    the `EAGER` policy raises an error.

# Visual Generation Models

TensorRT-LLM provides beta support for diffusion-based image and video generation.
For full documentation, see the [Visual Generation](./visual-generation.md) page.

## Supported Models

| HuggingFace Model ID | Tasks |
|---|---|
| `black-forest-labs/FLUX.1-dev` | Text-to-Image |
| `black-forest-labs/FLUX.2-dev` | Text-to-Image |
| `black-forest-labs/flux-3-image-klein-base` | Text-to-Image, Image-to-Image |
| `black-forest-labs/flux-3-image-klein` | Text-to-Image, Image-to-Image |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Text-to-Video |
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Text-to-Video |
| `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.1-I2V-14B-720P-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | Text-to-Video |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Image-to-Video |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Text-to-Video, Image-to-Video |
| `Lightricks/LTX-2` | Text-to-Video (with Audio), Image-to-Video (with Audio) |
| `Lightricks/LTX-2.3` | Text-to-Video (with Audio), Video-to-Video (with Audio) |
| `MiniMaxAI/MiniMax-H3` | Text-to-Video, First/Last-Frame-to-Video, Reference-to-Video (all with Audio) |
| `FastVideo/FastVideo-FastH3-8-Step-V2` | Text-to-Video (with Audio, 8-step distilled) |
| `Qwen/Qwen-Image` | Text-to-Image |
| `Qwen/Qwen-Image-2512` | Text-to-Image |
| `Qwen/Qwen-Image-Layered` | Image-to-Image |
| `Qwen/Qwen-Image-Edit-2511` | Image Editing (text+images-to-image) |
| `nvidia/Cosmos3-Nano` | Text-to-Image, Text-to-Video, Image-to-Video |
| `nvidia/Cosmos3-Super` | Text-to-Image, Text-to-Video, Image-to-Video |
| `nvidia/Cosmos3-Super-Text2Image-4Step` | Text-to-Image (DMD2-distilled, fixed 4-step schedule) |
| `nvidia/Cosmos3-Super-Image2Video-4Step` | Image-to-Video (DMD2-distilled, fixed 4-step schedule) |
| `nvidia/Cosmos3-Edge` | Text-to-Image, Text-to-Video, Image-to-Video (Nemotron-dense backbone, 480p-native) |
| `nvidia/Cosmos3-Edge-FP8` | Text-to-Image, Text-to-Video, Image-to-Video (static ModelOpt FP8, W8A8/W8A16 step policy) |
| `nvidia/Cosmos3-Nano-Sim-Bimanual` | Action-conditioned video (forward dynamics from a first frame and an action trajectory, generated chunk by chunk over a K/V cache) |

### Feature Matrix

| Model | FP8 blockwise | NVFP4 | TeaCache | CFG Parallelism | Ulysses Parallelism | Parallel VAE | CUDA Graph | torch.compile | trtllm-serve | Attention2D | Ring Attention | Tensor Parallelism | Text Encoder TP |
|---|---|---|---|---|---|---|---|---|---|--|--|--|---|
| **FLUX.1** | Yes | Yes | Yes | No | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | No |
| **FLUX.2** | Yes | Yes | Yes | No | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | No |
| **FLUX 3 Klein Base** | Yes | Yes | No | Yes | Yes | No | Yes | Yes | Yes | No | No | Yes | No |
| **FLUX 3 Klein** | Yes | Yes | No | No | Yes | No | Yes | Yes | Yes | No | No | Yes | No |
| **Wan 2.1** | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No |
| **Wan 2.2** | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No |
| **LTX-2** | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No | No |
| **LTX-2.3** | Yes | Yes | Single-stage T2V only | No | Yes | Yes | Yes | Yes | Yes | No | No | No | No |
| **MiniMax-H3** | Yes | Yes | No | No | Yes | Yes | No | Yes | Yes | No | No | Yes | Yes |
| **FastH3** | Yes | Yes | No | No | No | No | No | Yes | Yes | No | No | No | No |
| **Qwen-Image** | Yes | Yes | Yes | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | No | No |
| **Qwen-Image-Layered** | Yes | No | No | No | No | No | Yes | Yes | Yes | No | No | No | No |
| **Qwen-Image-Edit-2511** | Yes | Yes | No | Yes | Yes | No | Yes | Yes | Yes | No | No | No | No |
| **Cosmos3** [^32] | Yes | Yes | No | Yes | Yes | Yes | Yes | Yes | Yes | No | No | Yes | No |

[^32]: `nvidia/Cosmos3-Nano-Sim-Bimanual` generates the video chunk by chunk over a K/V cache instead of denoising the whole clip, and needs the `CUDNN` or `TRTLLM` attention backend. For this checkpoint, Ulysses parallelism, CUDA Graph and `trtllm-serve` are supported. Tensor parallelism, CFG parallelism and static FP8 checkpoints are refused at load. torch.compile does not apply: it covers a forward path the chunked generation does not run. The remaining columns have not been validated on this checkpoint.

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Developing MAGI-2 with Modeling V2

This family follows the [VisualGen Modeling V2 developer guide](../../README.md). It has one target, [preview/](preview/), for the BF16 checkpoint [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview). Run it from the repository root, with a local copy of the checkpoint or its Hugging Face ID in `$MAGI2_CHECKPOINT`:

```bash
python examples/visual_gen/models/magi2_preview.py \
    --model "$MAGI2_CHECKPOINT" \
    --visual_gen_args examples/visual_gen/configs/magi2-preview-bf16-4gpu.yaml
```

The checkpoint has no `model_index.json`; the registry recognizes its directory layout. To serve it:

```bash
trtllm-serve "$MAGI2_CHECKPOINT" \
    --visual_gen_args examples/visual_gen/configs/magi2-preview-bf16-4gpu.yaml
```

## Where the parts are

| Part | Component | Catalog entry |
| --- | --- | --- |
| Attention with one learned sink per head | [attention.py](components/attention.py), [attention_backends.py](components/attention_backends.py) | [catalog/attention/](../../catalog/attention/), one entry per backend |
| Multi-head experts | [feed_forward.py](components/feed_forward.py) | [cutlass_bf16_moe.py](../../catalog/moe/cutlass_bf16_moe.py), and the router [noaux_tc_op.py](../../../../modeling_v2/catalog/moe/noaux_tc_op.py) of the LLM catalog |
| Four residual streams mixed by Sinkhorn matrices | [hyper_connection.py](components/hyper_connection.py) | [hyper_connection.py](../../catalog/residual/hyper_connection.py) |

`CUDNN` and `TRTLLM` take the sinks in the kernel, and `VANILLA` in its softmax. `FA4`, `CUTEDSL` and `FLASHINFER` return the log-sum-exp of each query, and the component rescales the output with it.

## Parallelism and memory

Ulysses splits the tokens and the attention heads, and also the 12 expert heads. The expert weights are most of the transformer, so `ulysses_size` sets the memory per GPU and must divide 12. CFG parallelism runs the two guidance branches on two groups of ranks and does not reduce the memory. Rank 0 also holds the text encoder.

## Numerics to keep

- The Sinkhorn epsilon stays at 1e-30. In some layers the entries that decide the result are near 1e-22, and the kernel adds the epsilon to every entry. With 1e-12 the output is wrong. The kernel also starts from a softmax, and the official code from a division by the largest entry. On real activations, this changes the mixed streams of a layer by a relative error of at most 1.2e-4, which is less than the effect of the official BF16 rounding of the coefficients.
- The first frame is rounded to BF16 and then encoded in FP32, as in the official code.
- Rounding changes which experts a token uses, and the differences grow over the denoising steps. For parity, compare single transformer calls or one-step videos. A video at the default 100 steps only shows whether the output is clearly broken.

## Not supported

Audio decoding (the audio latents are denoised with the video and dropped), the 1080p refiner, clips other than 10 seconds, quantization, CUDA graphs, `torch.compile` with `enable_fullgraph`, caching, offloading, runtime LoRA, and every `parallel_config` option except `ulysses_size`, `cfg_size` and the parallel VAE. Unsupported engine options fail at load, and another clip length fails the request.

The distilled `turbo_vae` decoder, which the official code uses, is not supported either. Videos are decoded with the Wan 2.2 VAE in `vae/`, so compare latents with the official code, or decode the official latents with that VAE.

A prompt is cut after 7000 tokens, as in the official code.

## Tests

- Unit tests: [tests/unittest/_torch/visual_gen/modeling_v2/models/magi2/](../../../../../../tests/unittest/_torch/visual_gen/modeling_v2/models/magi2/)
- LPIPS against the official code: [tests/integration/defs/visual_gen/modeling_v2/magi2/](../../../../../../tests/integration/defs/visual_gen/modeling_v2/magi2/)

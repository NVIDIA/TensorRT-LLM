<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Inkling 2

`Inkling2ForConditionalGeneration` (`thinkingmachines/Inkling-2-Small`): a 48-layer MoE text decoder
(hidden 4608, 384 routed experts, top 8) with a vision tower. The family implements both; the
DSpark drafter it ships with is not used.

## What the architecture needs

* **Attention without rotary embeddings.** Position enters through a relative bias each token mixes
  per head from 16 bias-vs-distance profiles (`rel_logits_proj`), over distances below 1024. 40
  sliding-window layers attend the last 1024 tokens; 8 global layers (5, 11, ..., 47) attend the
  whole prefix and scale q and the relative states by `tau = 1 + 0.1 ln(max((p + 1) / 8192, 1))`.
  Each token and head has a sink logit, and the output is gated by `sigmoid(gate)`. q, k and the
  relative states are L2-clipped; v is RMS-normalized without a weight.
* **Short convolutions.** Width-4 causal convolutions with a residual run on k and v (dynamic
  per-token taps on the global layers) and on each sublayer's output. Their windows are
  per-request state, which the KV cache manager keeps as the recurrent state of a twin of each
  layer.
* **Block attention residuals.** Every 6 layers the residual stream closes a block; each
  sublayer reads a learned softmax mix of the normalized blocks and the current partial block.
* **Experts.** fp32 sigmoid router with a selection bias; SiTU activation
  (`4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)`). The checkpoint stores layers 0-39 in NVFP4 (with
  per-token 4/6 NVFP4 activations) and layers 40-47 in MXFP8.
* **Images.** Never resized: an image is padded to 40x40-pixel tiles and each tile is one prompt
  token. An image's side is at most 4,096 pixels (`MAX_IMAGE_SIDE`), the top of the range the
  model card gives; the input processor and the admission check refuse a larger image. A
  23-layer ViT (width 1024, 20-pixel patches, a learned 32x32 position grid
  interpolated to the image, 2-D rotary, a class token, layer scales) runs on each image alone; a
  merger turns each tile's 2x2 patches into one row of the text width, which replaces the
  normalized embedding of the tile's placeholder token (`<|unused_200054|>`).

## Layout

```text
inkling2/
├── config.py               # InklingDims, InklingVisionDims: the decoder's and the ViT's shapes
├── inputs.py               # the input processor: image tiles and their placeholders
├── routing.py              # Inkling2ForConditionalGeneration -> target, or NoTarget
├── kernels/                # Triton: short convolution, paged attention with the relative bias
├── ops/                    # OpWrappers: conv, attention prologue and core, residual mix,
│                           # router, NVFP4 experts (FlashInfer CuTe DSL), MXFP8 experts,
│                           # vision embedding, 2-D rotary and attention
└── inkling_2_small_nvfp4__sm_103__tep4/
    ├── weights.py          # weight table: TP4 heads, EP4 experts, kernel layouts, the ViT
    ├── modeling.py         # the 48-layer forward and the engine shell
    ├── vision.py           # the ViT and merger, and the engine's image bookkeeping
    └── cache.py            # MambaHybridCacheManagerV2: attention pages and convolution windows
```

## Target `inkling_2_small_nvfp4__sm_103__tep4`

The released checkpoint on one GB300 tray: attention TP4 (12 query and 2 KV heads per rank), MoE EP4
(96 experts per rank), BF16 KV cache, text and images (the ViT replicated on every rank). Every step
may run under the overlap scheduler, and prefill may be chunked. Decode steps run under CUDA graphs
when those are on. So does a final one-token context (a one-token prompt or last chunk), which the
engine runs as a decode row. Other steps that compute prompt tokens run eagerly. Disaggregated
serving runs on the Python NIXL cache transceiver, which moves the convolution windows with the KV
cache. With KV cache block reuse, a request resumes from the convolution windows saved at the
snapshot points of an earlier prompt (`kv_cache_config.mamba_state_config`). Routing refuses block
reuse in a server with a cache transceiver. Beam search and speculative decoding are not supported,
and `max_seq_len` is at most 262144. The target's model defaults turn block reuse off and set
`max_seq_len` to 262144 where the deployment leaves them unset. Routing admits any `SM103` GPU,
B300 too, though only GB300 was validated, and refuses any other deployment, saying which condition
failed.

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig


def main():
    llm = LLM(
        "thinkingmachines/Inkling-2-Small",
        tensor_parallel_size=4,
        moe_expert_parallel_size=4,
        max_seq_len=32768,
        max_num_tokens=8192,
        max_batch_size=64,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True),
        enable_chunked_prefill=True,
    )
    for output in llm.generate(["The capital of France is"], SamplingParams(max_tokens=16)):
        print(output.outputs[0].text)


if __name__ == "__main__":
    main()
```

The NVFP4 experts run FlashInfer's CuTe DSL fused MoE with SiTU and per-token 4/6 activations. The
MXFP8 experts run a grouped Triton MoE whose two GEMMs are block-scaled MXFP8 MMAs (`tl.dot_scaled`
on the E4M3 values and UE8M0 scales) with fp32 accumulation.

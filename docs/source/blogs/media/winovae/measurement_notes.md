<!-- sphinx-only
---
orphan: true
---
-->

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# WinoVAE measurement notes

These notes accompany the [WinoVAE article](../../tech_blog/blog38_WinoVAE_Faster_Video_Encoding_and_Decoding_in_TensorRT-LLM.md). The standalone benchmarks, the trained-weight accuracy tests, and the Sim-Bimanual generation run measure different workloads.

## Sim-Bimanual generation

The benchmark used the released [Cosmos3-Nano-Sim-Bimanual checkpoint](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Bimanual/tree/4c7a39edfaca8f5572286690d78a093238745c26) with TensorRT LLM [5c3a6db54e](https://github.com/NVIDIA/TensorRT-LLM/commit/5c3a6db54e4a4b760f4e0f9ca5f99908feceec27). It used the [forward-dynamics example configuration](https://github.com/NVIDIA/TensorRT-LLM/blob/5c3a6db54e4a4b760f4e0f9ca5f99908feceec27/examples/visual_gen/models/cosmos3/README.md#L293-L313) with the AgiBot 900-row action trajectory, first frame at 832 × 480, 30 fps, seed 42, and an attention window of 64 latent frames with eight sink frames. The checkpoint specifies four denoising steps and two latent frames per steady-state chunk. The benchmark used cuDNN attention and CUDA graphs for the transformer, with guardrails disabled in both runs.

For BF16 Wan VAE the benchmark adapted the stock encoder and decoder to the same streaming loop as WinoVAE. It kept the stock causal cache for each layer and applied the latent affine separately. The WinoVAE path used the released pipeline, which combines the affine with the decoder input convolution. Both produced tensors of dimensions `[1, 901, 480, 832, 3]` using identical chunk boundaries, postprocessing, and host handoff. The stock adapter and stock whole-clip decoder matched bit-for-bit on a five-latent-frame parity check at the workload resolution.

### Wall time

On one B300 SXM6 AC on Mon 14 Dec 2026, the benchmark ran two warmup and five timed `VisualGen.generate` calls per backend. Timing includes output transfer to the caller and excludes model loading and video-file encoding. BF16 Wan VAE samples ranged from 20.466 to 20.513 s and WinoVAE samples from 14.069 to 14.133 s. Median busy SM clocks were 1530 and 1492 MHz respectively under a 1100 W cap. The power cap engaged for more than 99% of busy samples in each run.

### Run the paired benchmark

Download the benchmark script and run it from a CUDA-enabled checkout at the revision above with one B300 visible. Use a local copy of the pinned checkpoint and the checkout's `cosmos3-nano-sim-1gpu.yaml` configuration. The BF16 adapter is installed only in the benchmark's worker process. [End-to-end benchmark script](bench_sim_bimanual.py)

To run the comparison on a public 901-frame clip, use `agibot_mixed_028_bulk_seed2026` from the model card's mixed-action example. Save that manifest row as `request.json`, resize the initial image to 832 × 480 as `first_frame.png`, and save the supplied action trajectory as `actions.json`. The published timings above used a different AgiBot clip with the same resolution and frame count. [Public mixed-action example](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Bimanual/blob/4c7a39edfaca8f5572286690d78a093238745c26/README.md#usage-example)

```bash
for backend in winovae bf16_wan; do
  TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 python /path/to/bench_sim_bimanual.py \
    --backend "$backend" \
    --checkpoint /path/to/Cosmos3-Nano-Sim-Bimanual \
    --config examples/visual_gen/configs/cosmos3-nano-sim-1gpu.yaml \
    --request request.json --image first_frame.png --actions actions.json \
    --output "sim-bimanual-$backend"
done
```

Each process writes per-run wall times to `samples.jsonl` and prints the median over five timed runs after two warmups.

### GPU profile

One separate matched capture per backend ran on a second B300 SXM6 AC on Tue 15 Dec 2026 using the same inputs, source, and checkpoint. Decoder totals sum CUPTI kernel and memory activity within 114 decoder calls and end before pixel formatting and host handoff. The total includes overlapping activity, which accounts for less than 3 ms per decode. The generation run profile includes decode, output handoff, the conditioning encode, and remaining GPU activity. These sums have a different denominator from the unprofiled wall-time measurements.

Each fused kernel contributes to one category. Convolution includes named direct convolution, spatial Winograd, and separate Winograd transforms. Other GEMMs with generic cuBLAS names are recorded separately with the underlying values. Median busy SM clocks were 1518.5 MHz for BF16 Wan VAE and 1477 MHz for WinoVAE in this capture. Both used the same 1100 W cap. [Saved measurements and archive checksums](data.json)

## Standalone VAE timings

The new B300 run uses TensorRT LLM [5c3a6db54e](https://github.com/NVIDIA/TensorRT-LLM/commit/5c3a6db54e4a4b760f4e0f9ca5f99908feceec27), seeded BF16 inputs and random weights at Cosmos3 VAE dimensions. Each decode call processes one latent frame per chunk. WinoVAE uses `encoder_chunk_frames=24` and `frame_buffer_chunks=4`. Latency is the median CUPTI span from the first GPU kernel’s start to the last kernel’s completion over ten graph replays, after two warmups, with 128 MiB of L2 flush before each replay. The data records each backend order separately.

```bash
python tests/microbenchmarks/bench_wan_vae.py \
  --label wan-vae-720p --out-dir /tmp/wan_vae \
  --shapes t2v_720p_189f --ops decode,encode --dtype bfloat16 \
  --backends native,winovae --seed 1234 --decode-chunk 1 \
  --winovae-opts encoder_chunk_frames=24,frame_buffer_chunks=4 \
  --warmup 2 --iters 10 --skip-accuracy
```

The B300 run used a 1100 W cap. Median SM clock and power across the two orders and samples with at least 50% GPU utilization were 1882 MHz and 1042 W. The GPU reported software power limiting in 97.5% of those samples.

The saved data also includes the November 1 B300 sweep at an unrecorded source revision. It used the same warmup and CUPTI graph timing protocol. Its streaming step metric covers two latent frames producing eight output frames.

### Spatial convolution sweep

The GB200 sweep on Mon 26 Oct 2026 uses random FP16 inputs, four input frames, CUDA-graph replay, L2 flush, and the median CUPTI first-to-last span over 20 measurements. Timings include input and output transforms. The 1024-channel 1440p case exceeded the device memory available to the transformed buffers. The fused width-only path was measured at 256 output channels starting at 360 × 640. The raw sizes and timings for all methods, including the F4 cuBLAS series, are in the saved data. The exact kernel snapshots are unavailable.

### Incremental optimization measurements

The GB200 series measures complete 189-frame 720p encode and decode from Thu 15 Oct to Fri 16 Oct 2026. The first-frame Conv2d comparison on one 1024 × 1024 image is 20.95 to 9.17 ms. The encoder reduction from 921.09 to 741.00 ms includes downsampling fusion, block-exit Winograd combines, and deferred biases. The saved series gives all intermediate readings. It does not identify each kernel snapshot.

The separate 1614.71 ms point used revision `c79e84335cff` on Tue 27 Oct 2026. It used BF16 random tensors, one latent frame per chunk, two warmups, ten graph replays, and CUPTI timing with L2 flush. The matched BF16 Wan VAE time for that run was 5959.28 ms. Separate GB200 telemetry checks observed a 1200 W cap and SM clocks around 900 to 1040 MHz under software power limit.

## Trained-checkpoint accuracy

The trained-weight test ran on one B300 with the same TensorRT LLM revision and released Sim-Bimanual VAE weights as the generation experiment. It uses 121 frames per excerpt and disables TF32 for the FP32 reference. Decoding processes one latent frame per chunk. Both BF16 decoders receive the same latents, encoded in FP32 and rounded to BF16 once. FP32 Wan VAE receives those same rounded values converted back to FP32. Encoding compares the BF16-produced latents directly with the FP32 encoder's latents.

| Input excerpt | Start | Input dimensions | Test dimensions |
| :--- | ---: | :--- | :--- |
| [Big Buck Bunny](https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov.zip) | 60 s | 1280 × 720 | 1280 × 720 |
| [Sintel official trailer](https://download.blender.org/durian/trailer/sintel_trailer-720p.mp4) | 18 s | 1280 × 720 | 1280 × 720 |
| [Tears of Steel](https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov) | 75 s | 1280 × 534 | 1280 × 720, padded vertically |

The excerpts use 24 fps with lossless FFV1 storage. Decode PSNR uses a peak-to-peak range of 2 on the output tensors in [−1, 1] and squared error pooled over all frames. LPIPS uses AlexNet v0.1 and averages all 121 full-resolution frame distances. The figure uses zero-based frame 60 from the Big Buck Bunny excerpt. Its panels are resized for display. [Saved metrics and input hashes](data.json) · [Big Buck Bunny excerpt terms](https://peach.blender.org/about/)

An earlier GB200 test on a different clip used FP32 Diffusers as reference. The old benchmark at `797f8bc5b345` constructs its comparison tensor with FP32 Diffusers. This is the origin of the 0.3448% WinoVAE and 0.3695% BF16 decode errors from the earlier test.

## Memory

The first-call peak for the synthetic 189-frame 720p benchmark uses one B300, the same revision and settings as the latency table, and a fresh model for each operation and backend. Allocation includes resident model weights, the active input, and temporary storage during the first eager call. CUDA-graph memory is outside this measurement.

A separate historical comparison uses the trained Cosmos3-Nano checkpoint and a 121-frame clip at 832 × 480 or resized to 1280 × 720. The decoder receives shared BF16-rounded latents from an FP32 Wan VAE encode. The allocation counter resets immediately before the first untimed decoder call, with the model and input already resident. The peak includes live tensors, temporary storage, and initialization or tuning during that call. It excludes CUDA-graph capture. Allocation is expressed in GiB using `torch.cuda.max_memory_allocated() / 2**30`.

The frame-buffer capacity experiment uses one B300, random Cosmos3-sized weights, one latent frame per chunk, and the median of three CUPTI measurements under CUDA-graph replay. The exact implementation revision is unavailable. [Recorded capacity results](https://github.com/NVIDIA/TensorRT-LLM/pull/21576)

## Precision study

The spatial-F4 simulation uses 64 tiles, 1024 input channels, 64 output channels, and three held-out seeds. Source tensors are BF16-rounded Gaussian values. Transforms and contraction use FP64, with V, U, and M rounded to the tested storage type. Final output rounding is excluded.

Let bᵢ and gᵢ be rows of the input and filter transforms, and aᵢ a column of the output transform. The sensitivity objective is κ = (1/12) Σᵢ ‖aᵢ‖² ‖bᵢ‖² ‖gᵢ‖². Under an independent relative-rounding noise model with RMS amplitude τ at each of three storage boundaries, relative output RMS error is approximately √3 τ κ. This model predicts average error under the stated noise assumptions. It does not bound the worst case.

Eight differential-evolution searches moved five finite points with infinity fixed. Another eight moved all six projective points. BFGS refined the candidates. The best-found set had κ = 4.742483, compared with 6.944444 for {0, 1, −1, 2, −1/2, ∞}. A separate exhaustive grid searched positive a,b ≤ 3 in {0, ±a, ±b, ∞}, with denominators 2, 4, 8, 16, and 32. The implemented {0, ±3/2, ±5/8, ∞} set has κ = 4.779807. Spatial and temporal F4 use different coefficient sets.

The best-found continuous spatial-F4 representative was {0, ±1.5350571, ±0.6514416, ∞}.

The larger-tile experiments use 32 tiles, 1024 input and output channels, and three seeds. For optimized F8, scaling input and filter coordinates by powers of two, with compensating output-transform scaling, reduced FP16 relative-L2 error from about 1.75 to 0.040. With textbook points, the same balancing reduced the error from about 100 to 0.114. The extreme unbalanced failures came from transformed-filter underflow and subnormal precision loss. No overflow was observed. Balanced F6 reached about 0.73% and optimized balanced F8 about 4.0%. These are isolated convolution simulations.

## Arithmetic and workspace model

Figure 10 assumes equal channel counts C = 1024, a 3 × 3 filter, and FP16 storage for V and M. The model counts one addition per extra nonzero coefficient and one multiplication per nonzero coefficient other than ±1 in each row and column transform. Weight preparation is excluded. The point sequence is 0, 1, −1, 2, −1/2, 1/2, −2, 4, −1/4, with infinity appended as required by the tile size. The input-transform polynomials are monic, with leading coefficient 1. The implementation uses the optimized coefficients described in the precision study.

For F8, a one-dimensional input transform takes 138 operations and a one-dimensional output transform takes 100. Each 8 × 8 output tile uses 20 input transforms per input channel and 18 output transforms per output channel. At 1024 input and output channels, that gives (20 × 138 + 18 × 100) × 1024 / 64 = 72,960 transform operations per output pixel.

GEMM FLOPs count multiply-add as two. The workspace model counts V and M once each, excluding original inputs, outputs, weights, padding, and library workspace. Reading and writing both intermediates doubles their byte count before cache effects. Neither panel is a measured GPU performance curve. The source script's SHA256 and exact plotted values are in `data.json`.

## Reproducing the figures

Install Matplotlib and NumPy. From the repository root, run:

```bash
python docs/source/blogs/media/winovae/plot.py
```

The command regenerates the diagrams and plots from the [saved data](data.json). The accuracy image comes from the decoded Big Buck Bunny frame. The [plotting script](plot.py) also calls the [architecture and workload plots](overview_plots.py). To run a new component benchmark, use the command in the article.

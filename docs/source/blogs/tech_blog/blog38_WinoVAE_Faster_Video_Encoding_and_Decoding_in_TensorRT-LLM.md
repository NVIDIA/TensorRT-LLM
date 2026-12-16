<!-- sphinx-only
---
myst:
  enable_extensions: [deflist, substitution, dollarmath, amsmath, html_image]
---
-->

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# WinoVAE: Faster Video Encoding and Decoding in TensorRT LLM

By NVIDIA TensorRT LLM Team

## Abstract

In a 901-frame Cosmos3-Nano-Sim-Bimanual generation run on one NVIDIA B300, the Wan variational autoencoder (VAE) decoder accounted for nearly half of the measured GPU activity. WinoVAE accelerates the Wan 2.2 TI2V-5B VAE used by Cosmos3 in TensorRT LLM VisualGen by fusing memory passes and applying Winograd filtering to suitable layers. It also folds nearest-neighbor upsampling followed by a 3 × 3 convolution into phase-specific 2 × 2 filters. FP16 intermediates and optimized interpolation points control rounding error. With the released four-step checkpoint and guardrails disabled in both runs, WinoVAE reduced median end-to-end generation time from **20.49 to 14.09 seconds (31.2%)** on the same GPU.

## Contents

- [Motivation and decoder architecture](#motivation-and-decoder-architecture)
- [Methodology](#methodology)
- [Results](#results)
- [Benchmark and measurement notes](#benchmark-and-measurement-notes)
- [Conclusions](#conclusions)
- [Appendix](#appendix)
- [References](#references)

## Motivation and decoder architecture

### Decoding cost in Cosmos3 video generation

The transformer produces compressed video tensors called latents. The VAE decoder turns them into pixels. Cosmos3-Nano-Sim-Bimanual generates video in chunks using a fixed four-step denoising schedule. Fewer steps reduce transformer work per chunk, while the VAE still decodes every output frame. Earlier TensorRT LLM work identified this shift as a consequence of few-step generation. [Scaling video generation across an NVL72 rack](blog25_Scaling_Video_Generation_Across_NVL72_Rack_with_TensorRT-LLM.md#limitations-and-future-work)

For the released checkpoint on one B300, the BF16 Wan VAE decoder and its output handoff accounted for **9.65 of 20.35 seconds of recorded GPU activity** on an 832 × 480, 901-frame generation run. The bottom panel zooms in on the decoder itself.

<a id="figure-1"></a>

<div align="center">

<img src="../media/winovae/motivation.png" alt="GPU activity for the baseline Sim-Bimanual generation run, split into decode and handoff, conditioning encode, and other activity" width="490">

</div>

<div align="center">

<img src="../media/winovae/decoder_breakdown.png" alt="Baseline decoder activity by operation. Convolution takes 3.93 seconds and RMSNorm takes 2.39 seconds." width="490">

</div>

*Figure 1. Measured BF16 Wan VAE profile for the released four-step Sim-Bimanual generation run on one B300. The upper panel sums GPU activity for the generation run. The lower panel shows the work inside 114 decoder calls, before output handoff. Both panels use recorded CUPTI kernel and memory activity.*

Convolutions account for 40.8% of decoder GPU activity. RMSNorm alone accounts for 2.39 seconds. Elementwise operations, copies, and upsampling account for much of the rest. Winograd reduces the convolution work, while fusion reduces the memory passes between operations.

### Wan VAE decoder architecture

The baseline, **BF16 Wan VAE**, is TensorRT LLM's PyTorch implementation of the Wan 2.2 TI2V-5B VAE used in Cosmos3. We run both VAE implementations without `torch.compile`. The standalone benchmark replays CUDA graphs for both.

The decoder expands the latent representation through upsampling blocks. Spatial dimensions grow while channel counts decrease, so successive convolutions have different compute and memory costs. Residual blocks add a computed update to their input. Normalization and activation surround the convolutions with additional tensor reads and writes.

A typical 3 × 3 × 3 convolution mixes input channels over a 3 × 3 spatial neighborhood and three frames. It is causal: each output depends on the current and preceding frames. When decoding in chunks, the implementation carries the required history into the next call.

WinoVAE retains the trained weights and preserves these convolutions in exact arithmetic. Its starting point is an algebraic change: reuse combinations of neighboring inputs instead of computing every output's products independently. That creates fewer products, but also introduces transforms, temporary tensors, and new rounding errors. The implementation has to account for all of them.

<a id="figure-2"></a>

<div align="center">

<img src="../media/winovae/decoder_graph.png" alt="Decoder graph showing the mid block, four up blocks, channel counts, and frame dimensions" width="390">

</div>

*Figure 2. Decoder structure for a steady-state chunk containing one latent frame at 720p. Operations within each box run from top to bottom. Dimensions at the right are the outputs of each stage. The first chunk has separate causal-start behavior. The green stages have larger spatial maps and fewer channels. Unpatchify rearranges 12 feature channels into RGB pixels at twice the height and width.*

Attention runs in the mid block at the smallest spatial resolution. All three upsampling stages increase the spatial resolution, and two also increase the frame count. The final rearrangement produces RGB video.

At inference, each residual block computes

<a id="eq-residual-block"></a>

$$
\begin{aligned}
h_1 &= C_1\bigl(\mathrm{SiLU}(N_1(x))\bigr),\\
h_2 &= C_2\bigl(\mathrm{SiLU}(N_2(h_1))\bigr),\\
y &= S(x)+h_2.
\end{aligned}
\qquad (1)
$$

In <a href="#eq-residual-block">Eq. 1</a>, $N_1$ and $N_2$ are root-mean-square normalization (RMSNorm) over each pixel's channels. The activation is $\mathrm{SiLU}(x)=x\,\mathrm{sigmoid}(x)$. Each $C_j$ is a learned causal 3 × 3 × 3 convolution, including its bias. The shortcut $S(x)$ is $x$ when channel counts match, or a learned 1 × 1 × 1 projection otherwise.

Early convolutions have many channels and small spatial maps. Later convolutions have fewer channels and many more pixels. This shift changes how much time a kernel spends moving data relative to multiplying channels.

## Methodology

WinoVAE first fuses operations and avoids redundant tensor copies. It then folds nearest-neighbor upsampling into a smaller convolution and uses spatial or temporal Winograd according to the feature-map dimensions and channel counts. The model still takes BF16 inputs and produces BF16 outputs.

### Fusions and rewrites

#### Fusion of normalization, activation, and residual addition

Memory traffic also arises between convolutions. Bias addition, residual addition, normalization, and activation need many of the same tensor values. Executing each as a separate pass repeatedly writes and rereads an intermediate. WinoVAE combines compatible operations and writes directly into the buffer required by the next convolution.

<a id="figure-3"></a>

<div align="center">

<img src="../media/winovae/fusion.png" alt="Separate kernels write and reread two intermediate tensors; a fused kernel keeps those values on chip" width="340">

</div>

*Figure 3. A representative normalization and activation path. Both versions read the operands and write the convolution input. Fusion removes the two intermediate tensor write/read passes shown on the left.*

Normalization reduces across channels in FP32. The fused path also applies the affine transformation and SiLU. Its output can include the convolution's temporal transform or be placed beside the causal history, avoiding a separate concatenation of the full input window.

#### Fused padding and shortcut averaging in the encoder

The encoder maps pixels into latents by reducing spatial dimensions. A downsampling block processes its input through residual blocks and strided convolutions, then adds an averaged shortcut. BF16 Wan VAE makes a full tensor copy to lay out each of these intermediates.

The first copy prepares the spatial stride-2 convolution. Let $a$ be the last residual block's convolution output and $s$ its shortcut. BF16 Wan VAE first materializes $u=a+s$, then copies $u$ into a buffer with an extra zero row at the bottom and zero column at the right. WinoVAE combines the addition and padding into one write. For each frame and channel, it produces

<a id="eq-padded-residual"></a>

$$
p_{i,j}=
\begin{cases}
a_{i,j}+s_{i,j}, & 0\le i\lt H,\quad 0\le j\lt W,\\
0, & i=H\ \text{or}\ j=W.
\end{cases}
\qquad (2)
$$

The stride-2 convolution consumes the padded sum in <a href="#eq-padded-residual">Eq. 2</a> directly. This removes the write and reread of the unpadded sum $u$ while retaining the same padding and convolution.

The second copy is in the downsampling block's averaged shortcut. Let $r$ be the block input, and let $f_t$ and $f_s$ be the temporal and spatial reduction factors. BF16 Wan VAE gathers each $f_t\times f_s\times f_s$ neighborhood into channels using `reshape`, `permute`, and `contiguous`, then averages groups of

<a id="eq-shortcut-group-size"></a>

$$
g=\frac{C_{\mathrm{in}}f_tf_s^2}{C_{\mathrm{out}}}
\qquad (3)
$$

values. The `contiguous` operation copies the rearranged tensor. With spatial reduction by two, no temporal reduction, and twice as many output channels, <a href="#eq-shortcut-group-size">Eq. 3</a> gives $g=2$. One input channel's 2 × 2 patch supplies two output channels:

<a id="eq-shortcut-average"></a>

$$
\begin{aligned}
A(r)_{2c,t,i,j}
 &=\tfrac12\bigl(r_{c,t,2i,2j}+r_{c,t,2i,2j+1}\bigr),\\
A(r)_{2c+1,t,i,j}
 &=\tfrac12\bigl(r_{c,t,2i+1,2j}+r_{c,t,2i+1,2j+1}\bigr).
\end{aligned}
\qquad (4)
$$

WinoVAE reads the source elements in <a href="#eq-shortcut-average">Eq. 4</a> directly instead of materializing the rearrangement. The same kernel computes the mean and adds it to the main path's convolution output $z$ and deferred bias $b$:

<a id="eq-downsample-add"></a>

$$
y_{c,t,i,j}=z_{c,t,i,j}+b_c+A(r)_{c,t,i,j}.
\qquad (5)
$$

Other reduction factors use their corresponding groups, including the leading temporal zeros in BF16 Wan VAE when needed. The optimization preserves the grouping and averaging operation while removing the rearrangement buffer and separate addition passes. The timing of these changes appears in the [incremental measurements](#impact-of-the-optimizations).

#### First-frame convolution with zero temporal history

A causal 3 × 3 × 3 convolution can be written as three spatial convolutions. Split its weights into temporal slices $W_0$, $W_1$, and $W_2$, each containing a 3 × 3 spatial filter for every input/output-channel pair. Then

<a id="eq-causal-convolution"></a>

$$
y_t=W_0\ast x_{t-2}+W_1\ast x_{t-1}+W_2\ast x_t+b,
\qquad (6)
$$

where $\ast$ denotes spatial convolution with summation over input channels. The first two inputs are earlier feature frames, supplied from the causal history when available.

<a id="figure-4"></a>

<div align="center">

<img src="../media/winovae/causal_first_frame.png" alt="Temporal slices each contribute a spatial convolution. At the first frame, the earlier inputs are zero and only the current frame contributes." width="390">

</div>

*Figure 4. Splitting a causal 3D convolution along time. Each highlighted patch represents a 3 × 3 spatial neighborhood, with the same operation across all input channels. At sequence start, the two earlier feature frames are zero padding. Their convolution terms vanish. Bias is added once in either case.*

At sequence start, $x_{-2}=x_{-1}=0$, so <a href="#eq-causal-convolution">Eq. 6</a> reduces to

<a id="eq-first-frame"></a>

$$
y_0=W_2\ast x_0+b.
\qquad (7)
$$

WinoVAE evaluates <a href="#eq-first-frame">Eq. 7</a> by selecting the current-frame weight slice $W_2$ and running a 2D convolution with the original spatial padding and bias. It avoids assembling a three-frame input and executing the two zero-valued temporal contributions. This is a threefold reduction in convolution products for that output, before accounting for kernel overhead.

For an image-only decode, this first-frame case applies throughout the decoder. In a video, later frames need their history and use the full temporal computation. A one-frame chunk with nonzero history still needs all three temporal contributions. The image and video gains are measured separately in the [incremental measurements](#impact-of-the-optimizations).

### Folding a 3 × 3 filter into 2 × 2 filters

Nearest-neighbor 2× upsampling repeats each source pixel in a 2 × 2 block. A subsequent 3 × 3 convolution reads only four distinct input values. Instead of multiplying each copy separately, WinoVAE sums the weights that multiply the same value. The resulting 2 × 2 filter operates on the original low-resolution input.

<a id="figure-5"></a>

<div align="center">

<img src="../media/winovae/upsample_fold.png" alt="The same low-resolution input follows two paths: upsample then convolve with a 3 by 3 filter, or convolve with a folded 2 by 2 filter. The highlighted window contains four distinct pixel values." width="420">

</div>

*Figure 5. Equivalent computations of one output for one input/output-channel pair. The upper path repeats each input pixel into a 2 × 2 block, then applies the 3 × 3 filter to the dashed window. The lower path applies a folded 2 × 2 filter to the original input. In the highlighted window, four weights multiply A, two multiply B, two multiply C, and one multiplies D. Summing each group gives the lower filter and the same output $y$ in exact arithmetic. This example shows the odd-row, odd-column output phase (zero-based). The symbol $\ast$ denotes convolution.*

The grouping depends on whether the output row and column are even or odd. These four combinations are the **output phases**. WinoVAE prepares one 2 × 2 filter per phase and packs them into one convolution with $C_{\mathrm{in}}$ input channels and $4C_{\mathrm{out}}$ output channels. A gather interleaves the four channel groups into the enlarged image, using phase-dependent spatial offsets to preserve the original zero padding. The gather also adds the convolution bias and the upsampling block's shortcut.

This replaces nine products per output and channel pair with four, approaching a 2.25× arithmetic reduction on large images. The padded low-resolution convolution computes some unused border values, so the implementation's reduction is slightly smaller. It also avoids materializing the repeated input at four times the spatial size. Preparing the weight sums once preserves the convolution in exact arithmetic but changes floating-point rounding.

### Winograd minimal filtering

The example below is Winograd's $F(2,3)$ minimal-filtering algorithm, reproduced in [Lavin and Gray, *Fast Algorithms for Convolutional Neural Networks*, Section 4.1, Eq. (5)](https://arxiv.org/pdf/1509.09308#page=2).

Consider one channel and a three-tap filter. The inputs overlap between neighboring outputs:

<a id="eq-direct-f23"></a>

$$
\begin{aligned}
y_0 &= d_0g_0+d_1g_1+d_2g_2,\\
y_1 &= d_1g_0+d_2g_1+d_3g_2.
\end{aligned}
\qquad (8)
$$

Direct convolution in <a href="#eq-direct-f23">Eq. 8</a> computes six products. Winograd's $F(2,3)$ construction computes four:

<a id="eq-winograd-f23"></a>

$$
\begin{aligned}
m_0&=(d_0-d_2)g_0,\\
m_1&=(d_1+d_2)(g_0+g_1+g_2)/2,\\
m_2&=(d_2-d_1)(g_0-g_1+g_2)/2,\\
m_3&=(d_1-d_3)g_2.
\end{aligned}
\qquad (9)
$$

The outputs are recovered with $y_0=m_0+m_1+m_2$ and $y_1=m_1-m_2-m_3$. Substituting the products from <a href="#eq-winograd-f23">Eq. 9</a> into these expressions recovers <a href="#eq-direct-f23">Eq. 8</a>. WinoVAE computes each transformed filter variant on first use and caches it for reuse. If the weights change, the next use rebuilds the transform. Input combinations and reconstruction are evaluated for each tile.

In $F(m,r)$, $m$ is the number of outputs and $r$ the filter length. The construction replaces $mr$ direct products with $m+r-1$ transformed products. “Direct” below means ordinary convolution without the Winograd transforms.

<a id="figure-6"></a>

<div align="center">

<img src="../media/winovae/transform_stages.png" alt="Winograd input and filter transforms feed products, then an output transform reconstructs the tile" width="360">

</div>

*Figure 6. The one-dimensional construction. The fixed matrices B, G, and A implement input transformation, filter transformation, and reconstruction. WinoVAE transforms filters on first use and caches them for reuse. Input and output transforms run per tile on ordinary GPU execution units. With multiple channels, the product stage can use batched GEMMs on Tensor Cores. Each product index identifies one transform coordinate.*

#### Batched GEMMs across Winograd tiles

With multiple input channels, each $m_i$ becomes a sum of products over channels. We can evaluate the same coordinate $i$ for many tiles in one GEMM. Put each tile's transformed input channels in a row of $V_i$, and the transformed filters in $U_i$:

<a id="eq-coordinate-gemm"></a>

$$
\begin{aligned}
M_i &= V_iU_i,\\
V_i &: N_{\mathrm{tiles}}\times C_{\mathrm{in}},\\
U_i &: C_{\mathrm{in}}\times C_{\mathrm{out}}.
\end{aligned}
\qquad (10)
$$

The subscript 0 in $V_0$ selects the input combination for $m_0$ in <a href="#eq-winograd-f23">Eq. 9</a>. Its coefficients are $(1,0,-1,0)$ over a four-sample window. Figure 7 applies those coefficients at two window positions. Both resulting rows multiply the same filter matrix $U_0$, whose entries are the $g_0$ weights for each input/output-channel pair. Each of the other three products uses its own input combination and filter matrix. Together the four GEMMs supply the terms for reconstructing both output pairs.

<a id="figure-7"></a>

<div align="center">

<img src="../media/winovae/channel_flow.png" alt="Tile A places weights +1 and −1 at positions 0 and 2. Tile B shifts the same weights to positions 2 and 4. These differences form rows of V₀." width="430">

</div>

*Figure 7. Each $\mathbf{x}_j$ is the row vector of input channels at spatial position $j$. Shading marks the four samples in each tile. The shared sample $\mathbf{x}_2$ contributes with opposite signs in the two tiles. Each entry in the resulting $V_0$ row is the difference for one input channel.*

The important reuse is across outputs within a tile. Overlapping tiles still read shared input samples, but their reconstructed outputs are disjoint. Applying the one-dimensional construction along both rows and columns gives a two-dimensional Winograd convolution, denoted $F(h\times w, h_f\times w_f)$. Here, $h$ and $w$ are the **output tile height and width**, and $h_f$ and $w_f$ are the **filter height and width**. For stride 1 and no dilation, the required input tile has dimensions $(h+h_f-1)\times(w+w_f-1)$, as shown in Figure 8.

<a id="figure-8"></a>

<div align="center">

<img src="../media/winovae/spatial_tiles.png" alt="Two-dimensional Winograd notation for the input patch, filter and output tile dimensions" width="390">

</div>

*Figure 8. In $F(h\times w,h_f\times w_f)$, the first pair gives the output tile dimensions and the second gives the filter dimensions. The input extends far enough to cover the last filter position along each axis (unit stride and unit dilation).*

For $F(2\times2,3\times3)$, a 4 × 4 input patch produces a 2 × 2 output tile through 16 channel dot products instead of 36. For $F(4\times4,3\times3)$, a 6 × 6 input patch produces 4 × 4 outputs through 36 dot products instead of 144. Below, **spatial F2** and **spatial F4** abbreviate these two-dimensional constructions. More generally, spatial Fm means $F(m\times m,3\times3)$. Temporal or width-only Fm means the one-dimensional $F(m,3)$ along time or width, respectively.

For a 360 × 640 feature frame with 256 input and output channels, spatial F2 produces 57,600 tiles. Each of its 16 coordinate GEMMs multiplies a 57,600 × 256 matrix by a 256 × 256 matrix. F4 produces 14,400 tiles and uses 36 GEMMs. The coordinate index is the batch dimension, so these are batched GEMMs rather than a separate launch for every tile.

<a id="figure-9"></a>

<div align="center">

<img src="../media/winovae/coordinate_gemm.png" alt="Input and filter transforms produce 16 pairs of coordinate matrices for GEMMs; the output transform reconstructs tile A from one row of every product" width="680">

</div>

*Figure 9. Follow tile A (green) through the 16 coordinate GEMMs for spatial F2. Its 4 × 4 input patch supplies one row to each $V_i$. Each $U_i$ holds the corresponding coefficients of the 3 × 3 filters. WinoVAE transforms these filters on first use and caches them for reuse. The green lines gather tile A’s row from every product $M_i = V_iU_i$. The output transform combines those 16 rows into a 2 × 2 tile for each output channel. Tile B (orange) and the tiles below it use the same filters and occupy their own rows.*

The same idea applies along time. Temporal F4 combines four current frames and two history frames into six spatial-convolution problems, replacing twelve direct temporal contributions. Combined with spatial F4, the product count is $6\times36/(4\times16)=3.375$ per output and input/output-channel pair, compared with 27 for direct 3D convolution. This eightfold arithmetic reduction applies to that convolution. A complete decoder still includes transforms and other layers, and some levels have too few frames available to use temporal F4.

#### Interpolation points and FP16 intermediate storage

Model precision and intermediate precision are separate choices. WinoVAE keeps BF16 model inputs and outputs but stores transformed intermediates in FP16. Both formats occupy 16 bits. FP16 spends three more bits on the fraction, giving roughly eightfold finer spacing in its normal range, in exchange for a narrower exponent range.

Winograd evaluates polynomials at fixed interpolation points. It reconstructs the result from products of the evaluated values. The point set determines the transform coefficients. Different sets give the same convolution in exact arithmetic but change the sizes of the transformed values and how they cancel during reconstruction. The [appendix](#winograd-transforms-from-polynomial-interpolation) derives the transforms, and <a href="#eq-reconstruction-error">Eq. 14</a> shows how product error reaches the output.

We searched for points that reduce rounding sensitivity across the input, filter, and output transforms together. A continuous numerical search found a low-error set. A separate fraction grid found the nearby set $0,\pm3/2,\pm5/8,\infty$, which WinoVAE uses for spatial F4. The search does not prove global optimality. The [measurement notes](../media/winovae/measurement_notes.md#precision-study) give the sensitivity objective and search procedure. The [single-convolution simulations](#spatial-winograd-rounding-error) report the measured errors.

The temporal $F(4,3)$ transform uses a different set: $0,1,-1,2,-1/2,\infty$. Its transformed inputs, weights, and products also use FP16 storage. The point search and isolated error measurements in Table 1 apply only to spatial F4.

We also evaluated larger spatial tiles with balanced transform ranges. That balancing rescales input and filter coordinates by powers of two and compensates in the output transform. It prevents some underflow and subnormal precision loss, but cannot add fraction bits.

#### Spatial Winograd rounding error

The simulation in Table 1 compares storage formats and point sets for one spatial F4 convolution.

<a id="table-spatial-precision"></a>

*Table 1. Spatial-F4 simulation with BF16-rounded Gaussian source tensors. V, U, and M are rounded to the indicated storage type. Other arithmetic uses FP64. Ranges cover three held-out seeds. Final output rounding is excluded.*

| Spatial F4 points | FP16 error | BF16 error |
| :--- | ---: | ---: |
| 0, 1, −1, 2, −1/2, ∞ | 0.2468 to 0.2486% | 1.958 to 1.977% |
| Best-found continuous set | 0.1657 to 0.1674% | 1.331 to 1.335% |
| Implemented: 0, ±3/2, ±5/8, ∞ | 0.1699 to 0.1716% | 1.362 to 1.365% |

The implemented fractions retain nearly all the accuracy benefit of the continuous search and reduce simulated rounding error compared with the point set used for temporal F4. Their effect on runtime would require a separate timing comparison.

Larger tiles increase the numerical difficulty. In separate simulations, F6 reached about 0.73% FP16 storage error and optimized F8 about 4.0%, even after balancing the transform ranges. F4 provided a more useful combination of arithmetic reduction and accuracy for this implementation.

#### Winograd arithmetic and workspace per output pixel

The next obstacle is data movement. A direct cuDNN implicit-GEMM kernel computes a matrix multiplication using convolution patches assembled on demand, without storing the expanded input matrix. A Winograd implementation that materializes transformed inputs V and products M pays for those buffers as well as the transforms.

Figure 10 compares these costs for 1024 input and output channels. The arithmetic curve falls rapidly with tile size. Transform work grows, however, and runs on ordinary GPU execution units rather than Tensor Cores. Counting their FLOPs together would hide that difference.

<a id="figure-10"></a>

<div align="center">

<img src="../media/winovae/cost_flops.png" alt="GEMM arithmetic falls with tile size while transform work grows" width="460">

</div>

<div align="center">

<img src="../media/winovae/cost_workspace.png" alt="Extra transformed-input and product workspace per output pixel" width="460">

</div>

*Figure 10. Analytical costs per output pixel across all 1024 channels, with FP16 V and M. The axis labels $F(m\times m)$ denote $F(m\times m,3\times3)$ spatial convolutions. Transform counts use illustrative interpolation points. The lower panel measures extra high-bandwidth memory (HBM) capacity, not bytes transferred.*

For equal channel counts $C$, direct spatial convolution takes $18C^2$ FLOPs per output pixel, counting a multiply-add as two. Winograd's GEMMs take $2C^2(m+2)^2/m^2$. At 1024 channels, this is 18.9 million FLOPs for direct convolution, 8.4 million for F2, and 4.7 million for F4.

The V and M buffers occupy $4C(m+2)^2/m^2$ bytes per output pixel. That is 16 KiB for F2 and 9 KiB for F4 at 1024 channels, or 16 and 9 bytes per channel. Reading and writing both buffers doubles those bytes before cache effects: 32 KiB and 18 KiB per pixel. Original inputs, outputs, weights, and library workspace are outside this count. A fused kernel can avoid an intermediate round trip if it retains those values on chip.

#### Convolution kernel selection by layer shape

GEMM work grows with $C_{\mathrm{in}}C_{\mathrm{out}}$, while intermediate traffic grows with the individual channel counts. At high channel counts, reducing GEMM work can save more time than the transforms add. Later, when the feature maps are larger and channel counts smaller, eliminating memory passes becomes more important.

The two-dimensional paths apply Winograd along both height and width: $F(2\times2,3\times3)$ uses cuBLAS batched GEMMs, while $F(4\times4,3\times3)$ uses specialized Blackwell kernels in this comparison. The final 256-output-channel level uses a different decomposition: one-dimensional $F(2,3)$ along width, with direct filtering along height. This fused kernel keeps intermediates on chip and applies the output transform to accumulated GEMM sums held in Blackwell's Tensor Memory, an on-chip store for Tensor Core accumulators.

cuDNN's Winograd algorithms apply within a convolution. Folding upsampling and writing causal history during fused normalization require changes across operation boundaries. WinoVAE combines those changes with its own spatial and temporal transforms, and retains cuDNN where it runs faster. [cuDNN convolution algorithms](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.8.0/api/cudnn-ops-library.html#cudnnconvolutionfwdalgo-t)

<a id="figure-11"></a>

<div align="center">

<img src="../media/winovae/cudnn_sweep.png" alt="Speedup over cuDNN for two-dimensional Winograd and fused width-only Winograd with direct height filtering" width="470">

</div>

*Figure 11. Different implementations of the same spatial 3 × 3 convolution on one GB200, using random FP16 operands and four input frames. Blue and orange apply two-dimensional Winograd. Green applies one-dimensional Winograd along width and direct filtering along height in a fused kernel. Each timing includes transforms and reconstruction. Values above the horizontal dashed line beat direct cuDNN. The green series was measured only at 256 channels and the shown sizes.*

At 1024 channels, spatial F4 is 1.8 to 2.4× faster than cuDNN. At 512 channels the gain falls to 1.3 to 1.7×. At 256 channels, unfused F4 is slower than cuDNN from 180 × 320 upward. For a 360 × 640 feature map it takes 858.2 µs, against 654.8 µs for cuDNN. The fused width-only F2 kernel finishes in 516.7 µs, 1.66× faster than unfused F4 even though it computes about 2.7× as many products. It beats cuDNN by 1.27 to 1.35× across the tested 256-channel sizes. Applying Winograd along width reduces the product count from nine to six per output pixel and input/output channel pair. Fusion keeps the transformed inputs and products on chip.

WinoVAE selects a path using the channel count, feature-map dimensions, and number of frames at each decoder level. At the 1024-channel levels in Table 2 that produce one frame per chunk, spatial F2 groups the current frame and its two history frames along the GEMM reduction dimension. The cuBLAS path runs separate input and output transforms around batched GEMMs. On compute capability 10.x, specialized spatial F4 applies to eligible maps with at least 512 input channels and at most $360 \times 640$ pixels. Fused width F2 covers 256-output-channel layers with eligible input channels, a height divisible by 8, and a width divisible by 32.

<a id="table-kernel-selection"></a>

*Table 2. Representative steady-state routing on Blackwell GPUs with compute capability 10.x, for one latent frame per chunk at 720p. The first chunk and layers with other dimensions can use different paths.*

| Decoder level | Frames | Convolution path |
| :--- | ---: | :--- |
| Mid and first up block: 1024 channels | 1 | Spatial F2. Temporal taps in the channel reduction |
| Next up block: 1024 channels | 2 | Temporal F2 + spatial F4 |
| Next up block: 512 channels | 4 | Temporal F4 + spatial F4 |
| Final residual level: 256 output channels | 4 | Temporal F4 + fused width F2. Direct height filtering |

### Impact of the optimizations

On one GB200, successive optimizations took a 189-frame 720p decode from 5.96 s to 3.16 s before the first Winograd change. Fusing RMSNorm and SiLU was the largest measured step, from 5.96 s to 4.25 s. Folding upsampling and gathering the output phases took the decode from 4.22 s to 3.36 s. The first Winograd change brought it to 2.40 s, and the next frame-operations change to 2.36 s.

On the encoder, the final step fused padding and shortcut averaging alongside block-exit Winograd combines and deferred biases. That group reduced 720p encode time from 921 ms to 741 ms. For one 1024 × 1024 image, the separate first-frame rewrite reduced decode time from 20.95 ms to 9.17 ms. In the 189-frame video, the first-frame rewrite saved about 6 ms.

<a id="figure-12"></a>

<div align="center">

<img src="../media/winovae/incremental_latency.png" alt="GB200 encode and decode latency across successive optimization stages, with decode falling from 5.96 to 2.36 seconds" width="610">

</div>

*Figure 12. Median GPU time across successive 189-frame 720p benchmark runs on one GB200. Each point measures the complete encoder or decoder at that stage. The separate 1.61-second decode marker came from a later measurement and has no per-change attribution.*

## Results

### Standalone encoder and decoder latency

The standalone benchmark uses 189 frames at 1280 × 720 with seeded random inputs and weights at Cosmos3 VAE dimensions. Both implementations ran on the same B300. Times are median GPU spans from the first to last kernel under CUDA-graph replay.

<a id="table-component-latency"></a>

*Table 3. Standalone VAE latency for 189 frames at 1280 × 720 using the same TensorRT LLM revision as the Sim-Bimanual test.*

| GPU | BF16 encode | WinoVAE encode | BF16 decode | WinoVAE decode |
| :--- | ---: | ---: | ---: | ---: |
| B300 | 1.427 s | 0.440 s | 4.356 s | 1.235 s |

On B300, WinoVAE is **3.53× faster for decode** and **3.24× faster for encode**. Both decoders process one latent frame per chunk. Both encoders start with one input frame, then process four frames per pass in BF16 Wan VAE and up to 24 in WinoVAE. The encode speedup includes this change from 48 to 9 encoder passes.

### End-to-end generation latency on B300

On one B300, WinoVAE reduced the median time to generate 901 frames at 832 × 480 from **20.49 to 14.09 seconds**, a **31.2% reduction**. Both runs used the released Cosmos3-Nano-Sim-Bimanual checkpoint and four-step schedule, identical inputs, and transformer CUDA graphs. Guardrails were disabled in both runs. The baseline streamed the stock BF16 Wan VAE through a benchmark adapter with the same chunk boundaries and output handoff as WinoVAE. For each backend, we timed five generation runs after two warmups. [End-to-end benchmark script](../media/winovae/bench_sim_bimanual.py) · [Measurement notes](../media/winovae/measurement_notes.md#run-the-paired-benchmark)

A separate GPU profile of the same workload shows decoder activity falling from **9.63 to 2.41 seconds** over 114 calls. Convolution and its transforms fell from 3.93 to 1.75 seconds while their share of decoder activity rose from 40.8% to 72.6%. One conditioning-frame encode took 5.07 ms with BF16 Wan VAE and 2.16 ms with WinoVAE. The decode savings account for most of the end-to-end improvement.

<a id="figure-13"></a>

<div align="center">

<img src="../media/winovae/final_profile.png" alt="Matched BF16 and WinoVAE decoder GPU activity. Total activity falls from 9.63 to 2.41 seconds." width="540">

</div>

*Figure 13. Decoder activity on the same 901-frame Sim-Bimanual workload as Figure 1. The bars share a scale and sum CUPTI kernel and memory operations over 114 calls. Each fused kernel is counted in one category. The Other operations category includes GEMMs without a more specific kernel name. Separate unprofiled runs supply the end-to-end wall times.*

### Encoder and decoder accuracy against FP32 Wan VAE

We tested three public 121-frame excerpts at 1280 × 720 using the released Sim-Bimanual VAE weights on B300. The two BF16 encoders processed the same clip, and both decoders received the same BF16-rounded latents from the FP32 reference encoder. This isolates decoder error from encoder differences.

<a id="table-accuracy"></a>

*Table 4. BF16 Wan VAE → WinoVAE, each compared with FP32 Wan VAE. Relative L2 is the norm of the difference divided by the reference norm. PSNR measures pixel differences in decibels. LPIPS estimates perceptual difference per frame using AlexNet.*

| Clip | Encode relative L2 | Decode relative L2 | Decode PSNR (dB) | Decode LPIPS |
| :--- | ---: | ---: | ---: | ---: |
| Big Buck Bunny | 0.560% → 0.494% | 0.297% → 0.257% | 60.58 → 61.84 | 8.31e-05 → 6.74e-05 |
| Sintel (official trailer) | 0.932% → 0.898% | 0.227% → 0.184% | 60.16 → 61.97 | 1.72e-04 → 1.19e-04 |
| Tears of Steel | 0.898% → 0.907% | 0.229% → 0.185% | 60.99 → 62.83 | 1.02e-04 → 7.34e-05 |

<a id="figure-14"></a>

<div align="center">

<img src="../media/winovae/accuracy_comparison.png" alt="The same Big Buck Bunny frame reconstructed by FP32 Wan VAE, BF16 Wan VAE, and WinoVAE." width="690">

</div>

*Figure 14. Frame 61 of the Big Buck Bunny excerpt. Every decoder receives the same latents. Each reconstruction is resized for display. Big Buck Bunny © 2008 Blender Foundation / www.bigbuckbunny.org.* [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

Both decoders have comparable error on these excerpts. WinoVAE has slightly lower relative L2 and LPIPS in this decode test, while encode error is close in both directions. [Clip sources and measurement protocol](../media/winovae/measurement_notes.md#trained-checkpoint-accuracy)

### Frame-buffer capacity and peak memory

The transformed tensors in Figure 10 are only part of the memory footprint. WinoVAE also reserves frame buffers to reuse storage across chunks. `frame_buffer_chunks` controls their capacity: smaller buffers wrap more often and need more history copies, but reduce peak allocated memory.

<a id="table-frame-buffer"></a>

*Table 5. One B300, 189 frames at 1280 × 720, random Cosmos3-sized weights, and one latent frame per chunk. Timing uses CUDA graphs and the median of three CUPTI measurements. Memory is peak PyTorch allocation, expressed in GiB (2³⁰ bytes), rather than reserved allocator capacity.*

| Buffered chunks | Decode time | Peak allocated memory |
| ---: | ---: | ---: |
| 4 | 1300.2 ms | 17.48 GiB |
| 2 | 1304.9 ms | 16.47 GiB |
| 1 | 1310.3 ms | 15.96 GiB |

Reducing capacity from four chunks to one saves 1.52 GiB at a measured latency cost of 0.8%. The spatial Winograd workspace remains allocated at every frame-buffer capacity.

On the matched 189-frame 720p workload in Table 3, peak allocation on the first B300 decode increased from **12.74 to 17.30 GiB**. Peak encode allocation was **7.09 GiB** with four-frame BF16 Wan VAE chunks and **23.53 GiB** with WinoVAE chunks of up to 24 frames. Both measurements use fresh models, with weights and inputs already resident. [Measurement notes](../media/winovae/measurement_notes.md#memory)

## Benchmark and measurement notes

Run the standalone benchmark from the TensorRT LLM repository root on an NVIDIA Blackwell GPU with a CUDA-enabled build. It generates random weights and inputs and compares the BF16 Wan VAE and WinoVAE without downloading a checkpoint.

Timing requires the `cupti-python` and `nvidia-cuda-cupti` packages even with `--skip-accuracy`. Use the versions specified in the development requirements. [Development requirements](https://github.com/NVIDIA/TensorRT-LLM/blob/main/requirements-dev.txt)

```bash
python tests/microbenchmarks/bench_wan_vae.py \
  --label wino --out-dir /tmp/wan_vae \
  --shapes t2v_720p_189f --ops decode --skip-accuracy
```

To test trained weights on a clip, install PyAV (`av`), pass `--checkpoint /path/to/vae --video /path/to/clip.mp4`, and omit `--skip-accuracy`. The benchmark uses FP32 Wan VAE as its accuracy reference by default. The chosen frame count must fit the clip. [Wan VAE benchmark](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tests/microbenchmarks/bench_wan_vae.py)

The released Cosmos3-Nano-Sim-Bimanual pipeline uses BF16 WinoVAE automatically for encoding and decoding. The fused and Winograd paths covered here use batch size 1 and require the CuTe DSL package (`nvidia-cutlass-dsl`). The kernels compile on first use. The model guide gives the checkpoint, configuration, and full-generation command. [Sim-Bimanual forward-dynamics example](https://github.com/NVIDIA/TensorRT-LLM/blob/94bb5e0b166faf1ac690138e1a8b6dc9c0dad726/examples/visual_gen/models/cosmos3/README.md#L293-L313)

The companion notes give the benchmark setups, recorded values, and commands for regenerating the plots. [Measurement notes](../media/winovae/measurement_notes.md)

## Conclusions

Fusion saves time by reducing intermediate tensor traffic between convolutions. The 3 × 3-to-2 × 2 filter fold eliminates the enlarged convolution input, and Winograd kernel selection accounts for the different channel counts and feature-map sizes in each layer. In the released Sim-Bimanual workload, the combined changes reduce one-B300 generation time from **20.49 to 14.09 seconds**. The decoder spends about 73% of its remaining GPU activity on convolution and its transforms. Future work could evaluate which of these fusions and convolution kernels carry over to other VisualGen VAEs.

## Appendix

### Winograd transforms from polynomial interpolation

The transform coefficients come from polynomial arithmetic. To see the construction, take an auxiliary two-element sequence $a=[a_0,a_1]$ and the three filter coefficients $g=[g_0,g_1,g_2]$, and write

<a id="eq-polynomials"></a>

$$
\begin{aligned}
a(z)&=a_0+a_1z,\\
g(z)&=g_0+g_1z+g_2z^2.
\end{aligned}
\qquad (11)
$$

The product of the polynomials in <a href="#eq-polynomials">Eq. 11</a>, $c(z)=a(z)g(z)$, has four coefficients. Those coefficients are the full convolution of the two sequences, and the coefficient of $z$ is $c_1=a_0g_1+a_1g_0$. The variable $z$ records coefficient positions. It is not a pixel coordinate.

Instead of forming all six pairwise products, evaluate the polynomials at $0$, $1$, and $-1$, multiply their values, and also multiply their leading coefficients:

<a id="eq-polynomial-products"></a>

$$
\begin{aligned}
q_0 &= a_0g_0,\\
q_+ &= (a_0+a_1)(g_0+g_1+g_2),\\
q_- &= (a_0-a_1)(g_0-g_1+g_2),\\
q_\infty &= a_1g_2.
\end{aligned}
\qquad (12)
$$

The notation $\infty$ means selecting the leading coefficient, not evaluating floating-point arithmetic at infinity. The products in <a href="#eq-polynomial-products">Eq. 12</a> determine all four coefficients of $c(z)$:

<a id="eq-interpolation"></a>

$$
\begin{aligned}
c_0 &= q_0,\\
c_1 &= (q_+-q_-)/2-q_\infty,\\
c_2 &= (q_++q_-)/2-q_0,\\
c_3 &= q_\infty.
\end{aligned}
\qquad (13)
$$

Recovering polynomial coefficients with <a href="#eq-interpolation">Eq. 13</a> from the values in <a href="#eq-polynomial-products">Eq. 12</a> is **interpolation**. Evaluation at $0$ and $\pm1$ requires only sums and differences because their powers are zeros, ones, or signs. The interpolation step supplies the fixed factors such as $1/2$.

This example maps two sequence elements to four full-convolution coefficients. To obtain the sliding filter in <a href="#eq-direct-f23">Eq. 8</a>, hold $g$ fixed and transpose that $4\times2$ linear map: its transpose maps the four inputs $d_0,\ldots,d_3$ to $y_0,y_1$. Transposing the evaluation and interpolation steps produces the Winograd input and output transforms. The term $q_0$ contributes $+q_0$ to $c_0$ and $-q_0$ to $c_2$. The transposed step combines inputs as $d_0-d_2$. This is the first input combination in <a href="#eq-winograd-f23">Eq. 9</a>. The [Cook-Toom construction described by Lavin and Gray](https://arxiv.org/abs/1509.09308) generalizes this approach to larger tiles. <!-- codespell:ignore toom -->

For one-dimensional $F(m,r)$, the polynomial product has $m+r-1$ coefficients, so the construction needs that many independent values: four for $F(2,3)$, six for $F(4,3)$. Applying the six-point construction along both spatial axes gives the 36 coordinates of spatial F4. Other valid point sets give the same convolution in exact arithmetic, but change the transform coefficients, intermediate magnitudes, and cancellation during reconstruction. That changes how much rounding error reaches the output. [Floating-point analysis by Barabasz et al.](https://arxiv.org/abs/1803.10986)

### Rounding error in Winograd reconstruction

The four-product construction in <a href="#eq-winograd-f23">Eq. 9</a> is exact, but its terms can be much larger than the final output. Large intermediate values may cancel during reconstruction while their rounding errors remain. FP32 accumulation cannot recover bits already lost when the GEMM operands were stored.

For a spatial tile, the input transform $V=B^TdB$ and filter transform $U=GgG^T$ create the GEMM operands. Their coefficients can increase magnitudes before storage rounding occurs. The coordinate products accumulate over input channels to form $M$. The output transform then reconstructs $Y=A^TMA$. If the accumulated error in those coordinates is $\Delta M$, its contribution to the output is

<a id="eq-reconstruction-error"></a>

$$
\Delta Y \approx A^T(\Delta M)A + \Delta Y_{\mathrm{out}},
\qquad (14)
$$

In <a href="#eq-reconstruction-error">Eq. 14</a>, $\Delta Y_{\mathrm{out}}$ represents rounding in reconstruction itself. Errors introduced in V, U, or stored M pass through the output transform. Cancellation can make the exact output small without making the independently rounded errors small. Point optimization must account for the input, filter, and output transforms together. The size of the GEMM operands alone does not determine output error.

## References

vLLM-Omni's Wan VAE work shares several optimizations with WinoVAE, including channels-last layouts, normalization and activation fusion, encoder downsampling improvements, and first-frame 2D convolution. vLLM-Omni incorporated some of our Wan VAE optimizations with different fusion boundaries. [vLLM-Omni fast path](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/vae_fast_path/) · [Decoder fusions](https://github.com/vllm-project/vllm-omni/pull/7056) · [Encoder fusions](https://github.com/vllm-project/vllm-omni/pull/8067) · [First-frame convolution](https://github.com/vllm-project/vllm-omni/pull/8179)

Other related work on VAE kernels and compilation includes Triton operator fusions in fastvae and the layout, chunking, and `torch.compile` optimizations in Reactor's Wan decoder. [fastvae](https://github.com/Occipital-Labs/fastvae) · [Reactor's Wan decoder](https://www.reactor.inc/blog/optimizing-wan-decoder)

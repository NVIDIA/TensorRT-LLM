<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DeCo-Attention kernels

Attention kernels of DeCo-Attention in CuTe DSL, with their preparation. A call computes `softmax(q k^T / sqrt(128)) v`
per head for BF16 `q`, `k`, `v` of shape [B, SQ, H, 128], the queries and keys of one sequence, and returns BF16
[B, SQ, H, 128]. In cross-attention `k` and `v` hold another sequence of shape [B, SK, H, 128]. With grouped K/V
heads `k` and `v` hold Hkv heads, [B, SK, Hkv, 128], and each of them serves H / Hkv heads of `q`.

Every kernel runs the QK on block-scaled NVFP4 (or MXFP8 on `tcgen05`) Q' and K' of 128 head channels and r_q + r_k
compensation channels, which compensate the quantization error of the scores: r_q channels for the rounding residual of
Q and r_k for that of K. The kernels of a GPU family differ in the QK and PV formats, selected by `qk` and `pv`:

| GPU family | `qk` | `pv` | P and V | Row sum | r_q + r_k |
|---|---|---|---|---|---|
| `tcgen05`: B200, GB300, Rubin | `"nvfp4"` (default) | `"fp8"` (default) | E4M3, V smoothed over 128 keys | ones column of the PV MMA | up to 128 (default 32/32 on Blackwell, 64/64 on Rubin) |
| `tcgen05`: B200, GB300, Rubin | `"mxfp8"` | `"fp8"` (default) | E4M3, V smoothed over 128 keys | ones column of the PV MMA | up to 64 (default 16/16 on Blackwell, 32/32 on Rubin) |
| `sm120`: RTX PRO 6000 | `"nvfp4"` (default) | `"fp8"` (default) | E4M3, V smoothed over 128 keys | in the softmax | up to 64 |
| `sm120`: RTX PRO 6000 | `"nvfp4"` (default) | `"nvfp4"` | NVFP4, V smoothed over 16 keys | in the softmax | up to 64 |

The family is fixed per process: that of CUDA device 0, or of `CUTE_DSL_ARCH` when it is set.

TensorRT-LLM's `requirements.txt` installs PyTorch with CUDA, `nvidia-cutlass-dsl` (validated with 4.8.0 and 4.8.1),
`apache-tvm-ffi`, `cuda-bindings` and Triton. The tagged and paged Gram reductions use Triton.
The package imports its own modules relatively and, of TensorRT-LLM, only its logger (`tensorrt_llm.logger`).

## Interface

```python
import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import (
    attention, prepare, sample_rows, workspace_size,
)

q, k, v = (torch.randn(1, 4096, 8, 128, dtype=torch.bfloat16, device="cuda") for _ in range(3))
size = workspace_size(batch=1, seq_len=4096, heads=8)       # FP8 PV and the GPU's default ranks
workspace = torch.empty(size, dtype=torch.uint8, device="cuda")
out = torch.empty_like(q)

operands = prepare(q, k, v, workspace)     # contiguous BF16 [B, SQ, H, 128] in
attention(operands, out)                   # BF16 [B, SQ, H, 128] out
```

| Function | Result |
|---|---|
| `pv_formats()` | The PV formats of the current GPU; `NotImplementedError` on a GPU without kernels. |
| `qk_formats()` | The QK formats of the current GPU (`("nvfp4", "mxfp8")` on `tcgen05`, `("nvfp4",)` on `sm120`). |
| `default_rank(qk=None)` | Compensation channels for each of Q and K when `rank=None` on the current GPU and QK format. |
| `max_comp_channels(qk=None)` | The most compensation channels r_q + r_k of the current GPU for `qk` (NVFP4: 128 on `tcgen05`, 64 on `sm120`; MXFP8: 64 on `tcgen05`). |
| `rescale_thresholds(pv)` | The rescale thresholds that the attention of a PV format offers on the current GPU, the default first. |
| `min_seq_len(pv)` | On SM120 the default FP8 kernel requires 128 tokens. Explicit NVFP4 on SM120 and FP8 on the other supported GPUs take as few as one token. |
| `workspace_size(batch, seq_len, heads, device, pv, rank, *, bases, qk, qk_smoothing, seq_len_kv)` | The bytes of workspace of a call, which grow with the query length and with the key length `seq_len_kv` (that of `k` and `v` in cross-attention) at the head count of `q`. |
| `prepare(q, k, v, workspace, pv, rank, rows, valid_seq_lens, *, bases, grams, basis, qk, qk_smoothing, k_mean, valid_kv_lens, valid_q_lens)` | The operands of the attention, views into the workspace that hold until it is written again. |
| `attention(operands, out, *, rescale_threshold)` | `out`, written by the attention kernel. |
| `sample_count(s, rank=None, rate=None, min_rows=None, *, qk=None)` | Requested row count for a sequence of length `s`, including the sampling floor. It can exceed `s` for short sequences. |
| `sample_rows(seq_len, device, rank, tokens, *, rate, min_rows, qk)` | Basis row indices for `prepare`. A mask describes each sample's valid prefix by its token count. |
| `modality_grams(q, k, token_tags, tokens, *, q_rows, k_rows, visual_weight, kv_token_tags)` | FP32 Q and K mean outer products with the caller's modality weights, ready for `prepare(..., grams=...)`. `k` may hold grouped heads. `kv_token_tags` `[SK]`: the tags of the keys when SK differs from SQ. |
| `modality_k_mean(k, token_tags, tokens, *, k_rows, visual_weight, heads)` | Modality-weighted FP32 K channel means matching `modality_grams`, required with `prepare(..., grams=..., qk_smoothing=True)`. With grouped `k`, `heads` is the head count of `q`. With `kv_token_tags`, pass those as `token_tags`. |

`workspace_size` and `prepare` raise `ValueError` for a PV format, a QK format or a rank that the GPU does not
offer, for an unknown `bases` and for a sequence shorter than `min_seq_len(pv)`. Caller-supplied `grams` is mutually
exclusive with `rows` and `basis`. A pair (`rank`, `rows`, `basis`) is a tuple or a list of two.

- **Tensors.** `q`, `k`, `v` and `out` are BF16 tensors on one device, at 256-byte aligned addresses: every
  allocation is, and a view into one at an offset of a multiple of 128 elements. `out` has the shape of `q` and is
  contiguous; `q`, `k` and `v` are contiguous or the slices of a fused projection `[B, SQ, Hq + 2 Hkv, 128]`, which
  the preparation reads in place at the projection's pitch.
- **Grouped K/V heads.** `k` and `v` may hold Hkv heads, `[B, SK, Hkv, 128]`, where H is a multiple of Hkv. Head h
  of `q` attends head `h // (H / Hkv)` of `k` and `v`: the preparation reads that head in place, so the caller does
  not repeat heads. `workspace_size` takes the head count of `q`, and the output equals that of a call with each
  K/V head repeated H / Hkv times. With a hot tile (Method) the two outputs can differ. A kernel of the preparation
  compiles per H / Hkv.
- **Cross-attention.** `k` and `v` may have a sequence length SK of their own, with the batch of `q`.
  `workspace_size` then takes `seq_len_kv=SK`. The default draw samples the rows of K over SK, and a caller's
  rows index each tensor in its own sequence. Such a call takes `valid_kv_lens` and `valid_q_lens` in place of
  `valid_seq_lens` (below).
- **Workspace.** The caller owns it: a one-dimensional `uint8` tensor on the device of `q`, of at least
  `workspace_size(...)` bytes, at an address that is a multiple of 256. The same buffer can serve calls of
  different shapes. Each preparation writes its operands and scratch. A caller-supplied basis can be reused
  across calls as described below.
- **Compilation.** Kernels compile on first use and are cached per device and key. A key holds what changes the
  generated code: arguments of the call (the QK format, the rank, the bases kind, Q/K smoothing, the rescale
  threshold, valid lengths and the form of their rows, a passed basis, the Q heads per K/V head) and what a family
  derives from the shape and the SM count. The visual weight, the row counts and the values of a passed basis are
  run-time values. CuTe DSL compilations are logged with their key and time (logger `tensorrt_llm.logger`). Triton
  manages the tagged Gram kernel's compile cache.
- **Reproducibility.** A call returns the same bits for the same inputs on one GPU, whatever the workspace held.
  On sm_100a and sm_103a the work units of a last partial wave of the attention (a unit is two 128-row query tiles
  of one head; the wave has fewer units than the GPU has SMs) are split into pieces of the key sequence over the
  idle SMs, and each piece starts its own softmax anchor: the output of those units follows the SM count of the
  GPU, with the same error against the exact attention. sm_107a does not split, so its output does not depend on
  the SM count.
- **CUDA graphs.** After an eager warm-up with the same shape and arguments, `prepare` and `attention` can
  run in one graph using the supplied workspace and output. Warm-up compiles their kernels and builds the
  sampled rows and rotation matrix. A first use of any of them during capture raises a `RuntimeError`.
  Use `torch.cuda.graph` for masked sampling and for tagged Grams so PyTorch manages
  the intermediate storage throughout replay. Replay reads the current contents of the mask and tags.
  Clone sampled rows before modifying them because eager calls can share a cached draw.

```python
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    attention(prepare(q, k, v, workspace), out)
graph.replay()     # after writing new data into q, k, v
```

## Compensation

```python
rank = (48, 16)
size = workspace_size(batch=1, seq_len=4096, heads=8, rank=rank, bases="separate")
separate_workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
operands = prepare(q, k, v, separate_workspace, rank=rank, bases="separate")
attention(operands, out, rescale_threshold=2.0)
```

- **Rank.** `rank` gives the compensation channels of the two terms: a pair (r_q, r_k), an int r for (r, r), or
  `None` for the default of the GPU and QK format (NVFP4: 32 / 32 on B200, GB300 and RTX PRO 6000, 64 / 64 on Rubin;
  MXFP8: 16 / 16 on B200 and GB300, 32 / 32 on Rubin). Both are multiples of 16 from 0 up,
  and their sum is at most `max_comp_channels(qk)`. The Q-residual term projects the rounding residual of Q on r_q
  directions, the K-residual term that of K on r_k directions; 0 drops a term. Up to 64 channels in all the NVFP4 QK
  has 192 channels, above it 256. The MXFP8 QK has 128 channels without compensation and 192 with it; on B200 and
  GB300 it has 160 up to 32 compensation channels. Channels the terms do not fill are zero blocks. The attention
  kernels do not depend on how the channels are divided between the terms.
- **Bases.** `bases="shared"` (the default) takes the leading r_q and r_k eigenvectors of
  Gq / tr(Gq) + Gk / tr(Gk). `bases="separate"` takes the Q-residual directions from Gk and the
  K-residual directions from Gq. Pass it to both `workspace_size` and `prepare`.
  `DeCoQuantAttentionConfig` selects it with `basis="separate"`. Two active terms need
  two eigensolves. A single active term uses the other operand's basis.
  A Gram matrix whose trace is below `MIN_GRAM_TRACE` (2^-100, `constants.py`) counts as
  zero, as that of zero rows does: it leaves the sum, and a term whose sum is zero takes an orthonormal set that
  follows no token. Rows that small give scores too small to move a softmax weight, so the term has nothing to
  compensate.
- **Basis rows.** `rows` are the int32 indices of the tokens the Gram matrices are estimated on, a one-dimensional
  tensor on the device of `q` at a 16-byte aligned address (as every allocation is). A pair `(rows_q, rows_k)`
  gives Gq and Gk rows of their own. Both tensors must be one-dimensional, or both must use the
  per-sample form `[B, m]` with `valid_seq_lens`. Their sample counts can differ. The default,
  `sample_rows(seq_len, rank=rank)`, holds 1/256 of the tokens and
  at least twice the channels of the larger term (never fewer than 64). `rate` and `min_rows` change both:
  `sample_rows(seq_len, rank=rank, rate=1 / 64, min_rows=256)`; the draws of one length are nested, a smaller one
  being the start of a larger one. With a boolean `tokens` mask of shape `[B, seq_len]`, each sample draws
  from its first `n` rows, where `n` is the number of true mask entries. Rows follow the unmasked permutation
  order and repeat as needed to fill the `[B, m]` output. An empty prefix gives row 0.
  Masked draws keep one int32 permutation-rank table on the device per distinct padded length `SQ`
  (4 × `SQ` bytes). Keeping these tables lets a warmed length enter CUDA graph capture after other shapes run.
  Eager calls can reuse the last two draws when the supplied mask has a matching identity and version counter.
  Inference tensors have no version counter,
  so each call samples them again. A draw may hold fewer rows than the default. An empty one is rejected. A
  Gram matrix is summed in parts (`GRAM_PART_ROWS` rows, per family), so that a basis of many rows, up to every
  token, is as accurate as one of few.
- **Packed modalities.** Pass the result of `modality_grams` to `prepare(..., grams=...)`. Supply
  `visual_weight` in `[0, 1]` along with the visual row budgets `q_rows` and `k_rows`. When both groups are
  present, each Gram is `visual_weight` times the mean outer product of the sampled visual rows plus
  `1 - visual_weight` times the mean over all valid text and audio rows. A sample with one valid group
  uses its mean at full weight. An empty sample produces zero Grams. The returned tensor is
  contiguous FP32 with shape `[2, B, H, 128, 128]`, Q first and K second. The eigensolver applies its usual trace
  normalization to those matrices.
- **Caller basis.** `prepare` returns the basis it used as `operands.basis`. Each tensor is FP32
  `[B, H, directions, 128]` in the rotated frame, with the leading direction last. A shared basis or a single
  active term returns one tensor. Two active terms with `bases="separate"` return a pair. Rank (0, 0) returns `None`.
  Its rows are orthonormal, and the last r of them span the space of the r largest eigenvalues of the Gram matrix.
  `prepare(..., basis=...)` of a later call with the same batch, heads, rank and bases runs no eigensolver and does
  not use `rows`. The returned basis is a view into the workspace: the next call on that workspace that computes a
  basis writes it to the same place, and a call of another shape, rank or bases lays the workspace out anew, so a
  view is only valid while every intervening call on that workspace has the same shape, rank and bases and
  supplies the basis. To retain a single tensor, use `operands.basis.clone()`. For a pair, use
  `tuple(u.clone() for u in operands.basis)`.
- **Rescale threshold.** `attention(..., rescale_threshold=T)` takes one of `rescale_thresholds(pv)`: the running
  maximum of a row, its anchor, moves, and the output is rescaled, only when a key tile exceeds it by more than T
  binades (default 4). T trades the reach of P below the anchor against rescales: a lower value keeps weights
  further below the anchor and rescales more often. With FP8 PV the E4M3 codes of P reach 2^-(18 - T) of the
  anchor, and the kernels offer the values that keep at least the reach of the default: 4, 0 and 2. NVFP4 PV on
  `sm120` also offers 6 and 8.

## Valid lengths

```python
lens = torch.tensor([3000], dtype=torch.int32, device="cuda")     # one valid prefix length per batch element
attention(prepare(q, k, v, workspace, valid_seq_lens=lens), out)
```

`valid_seq_lens` is an int32 tensor [B] on the device of `q` at a 16-byte aligned address: batch element b holds
tokens on its first n = clamp(valid_seq_lens[b], 0, SQ) positions and padding after them.

- **Output.** The rows below n are the attention of the first n queries over the first n keys, and the rows from n
  on are zero, whatever `q`, `k` and `v` hold from n on. `None` (the default) is a call without padding. The kernels
  compute only the tiles that hold a valid token.
- **Lifetime.** The kernels read the tensor in place, in `prepare` and in `attention`, so it must hold until
  `attention` has run. A CUDA graph captured with a lengths tensor holds its address: the caller writes other
  lengths into the same tensor before a replay. A graph captured without lengths takes none later.
- **Basis rows.** The default draw is mapped into each valid prefix. `rows` given by the caller are taken as given,
  one-dimensional for every batch element or [B, m] per batch element; a row from n on stands for token n - 1. A
  draw of another rate or minimum, or a second row set, is therefore made within the valid tokens:

```python
seq_len = q.shape[1]
tokens = torch.arange(seq_len, device=q.device)[None] < lens[:, None]   # bool [B, seq_len]
rows = sample_rows(seq_len, q.device, tokens=tokens, rate=1 / 64, min_rows=256)   # int32 [B, m]
attention(prepare(q, k, v, workspace, rows=rows, valid_seq_lens=lens), out)
```

### Valid keys and queries

`valid_kv_lens` and `valid_q_lens` have the form of `valid_seq_lens`, for any SK, and exclude it. Batch element b
attends its first clamp(valid_q_lens[b], 0, SQ) queries over its first clamp(valid_kv_lens[b], 0, SK) keys. The rows
past the valid queries are zero, and so is every row of a batch element without valid keys.

## Paged block-causal attention

The VisualGen rollout cache supplies one row of the page table for each causal block.
The row lists the pinned prefix, the retained window and the current block. Every
query in the block sees the same prefix. A denoising pass can use one row and a
clean pass can submit several blocks together. In both cases the kernel uses full
attention within each row. Token-by-token triangular masks are outside this interface.

```python
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import (
    attention, prepare_paged,
)

# q is [B, SQ, Hq, 128]. The BF16 pool is [physical_pages, 2, Hkv, P, 128].
operands = prepare_paged(q, kv_pool, page_table, seq_lens_kv)
out = attention(operands, torch.empty(q.shape, dtype=q.dtype, device=q.device))
```

- The pool uses combined HND layout. Token `t` of row `b` lives at
  `kv_pool[page_table[b, t // P], :, :, t % P, :]` for page lengths 8, 16, 32, 64 or 128.
  The page table `[B, max_pages]` and visible lengths `[B]` are contiguous, 16-byte
  aligned int32 tensors on the device of Q. Live entries must name allocated pages.
  Empty prefixes produce zero output. Inactive pages and unused slots in the last
  page do not contribute to sampling, scaling or attention.
- Each pair of a batch row and KV head owns its compensation bases and quantization
  scales. For group size `G = Hq // Hkv`, the query at token `s` and head `h*G + r`
  becomes row `s*G + r` of KV head `h`. The Q Gram averages all G heads of each
  sampled token. The K Gram samples the visible prefix of that row. K and V are
  packed once per pair. The output uses the original head order. The limit is
  `B * Hkv <= 65535`.
- Preparation packs BF16 pages on every call. The page table width determines
  the workspace size and K Gram sample budget, so changing it can change the
  sampled keys. A warmed graph can replay with different page IDs and lengths.
- Q/K smoothing uses all rows up to 512. For longer inputs it keeps the first
  and last 64 rows and draws 384 interior rows without replacement. All heads
  share one draw for folded Q and one per visible K prefix in page table order.
  On graph replay the GPU filters a cached, seeded permutation by the current
  length. This draw is separate from Gram sampling and also runs at rank zero.
- By default, `prepare_paged` allocates the workspace. To reuse storage across calls,
  pass a contiguous uint8 `workspace` of `paged_workspace_size` bytes. The folded Q
  storage doubles as the folded output after packing. Keep the workspace intact
  until attention completes. Automatic allocation during capture requires
  `torch.cuda.CUDAGraph`.
- The contiguous `prepare` entry point retains its existing per-query-head basis.

### Reusing a basis within a denoising chunk

In Cosmos3 Sim with paged DeCo attention, set `"deco_reuse_basis": True` in
`pipeline_config` to estimate the compensation directions once per chunk. The
first denoising step saves a basis for each layer, batch row and KV head. Later
steps skip the Gram matrices and eigensolve, but still pack the current Q and
visible KV and recompute the active compensation terms. Clean passes and the
first step of the next chunk compute fresh bases. The option defaults to
`False` because reusing directions can change the output. Use nonzero compensation
rank and explicitly set `qk_smoothing=False` in the VisualGen DeCo recipe. The
default smoothing transform depends on the current inputs, so a saved basis
may no longer match the transformed channels on a later step.

With the kernel API, pass `basis=operands.basis` to `prepare_paged` on subsequent
steps with the same layer, batch order, KV heads, rank and basis mode. Each FP32
tensor has shape `[B, Hkv, directions, 128]`. Clone each tensor before recycling
its workspace. For CUDA graphs, keep the saved tensors at fixed addresses and
capture refresh and reuse separately.

## Method

For a score s = q k^T, quantizing q and k to NVFP4 or MXFP8 leaves the first-order error dq k^T + q dk^T. The
preparation rotates the 128 head channels of Q and K with a fixed sign-randomized Hadamard matrix, estimates on the
basis rows the directions that hold most of the energy of Q and K, and appends r_q + r_k compensation channels: the
rounding residual of one operand, projected on the directions of its term, against the projection of the other
operand. The QK is then one block-scaled product over 192 or 256 channels in NVFP4 and over 128, 160 or 192 channels
in MXFP8. Standalone `prepare` defaults to `qk_smoothing=False`; VisualGen's `DeCoQuantAttentionConfig` defaults to
`qk_smoothing=True`. With `qk_smoothing=True`, preparation draws up to 512 stratified valid rows on chip and moves the
sampled K mean toward zero, at most to the sampled midrange (`0` when their signs differ). It then equalizes the
per-channel token-normalized peaks of Q and K within `[1/32, 32]`. A supplied K Gram whose uncentered trace is below
`MIN_GRAM_TRACE` still counts as zero.

The attention runs the online softmax over tiles of 128 keys. It forms P without an exponential instruction: a fused
multiply-add puts the scaled score on the subnormal grid of FP32, and a hardware conversion rounds it to E4M3 or
E2M1. The running maximum of a row moves, and the output is rescaled, only when a tile exceeds it by more than T
binades (4 by default). The E4M3 codes of P hold weights down to 2^-(18 - T) of the row's anchor, 2^-14 at the
default T; a smaller weight rounds to zero and leaves the row sum with it, so a row whose mass lies in thousands of
keys that far below its maximum loses that mass. V smoothing subtracts from V its means over blocks of keys before
the cast and adds them back weighted by the block sums of P.

**Hot key tile.** With FP8 PV and no valid lengths, the preparation moves the 128 highest-score keys of each K/V
head to the last full key tile, so the online softmax reaches its maximum late and the other keys keep their weights
on the E4M3 grid of P. The score of a key is its dot product with the mean of the sampled rows of Q. Keys and values
move together, so the exact result is unchanged.

## Layout

```
tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention/
  api.py          workspace_size, prepare, attention and the queries of the GPU: argument checks, defaults,
                  dispatch to the family
  paged.py        paged_workspace_size, prepare_paged and group statistics from paged KV
  inputs.py       compensation ranks, sampled rows, weighted modality Grams and the Hadamard rotation
  constants.py    head dimension, QK channels and blocks, bases, rescale threshold, score prescale
  target.py       compile target and the hardware capabilities the kernels branch on
  runtime.py      the buffers of a call in the workspace, pointers, the current stream, the compile cache
  common/         what both families use: inline PTX and its emitter (ptx.py), DSL primitive imports (dsl.py),
                  typed memory access (mem.py), packing and scaling arithmetic (expmath.py), the state object of
                  a kernel body (state.py), the hot key tile (hot_tile.py)
  tcgen05/        B200, GB300, Rubin
    ptx.py, tmem.py   inline PTX of the family, tensor-memory loads and stores
    qk.py             the NVFP4 and MXFP8 QK
    prep/             preparation of Q and K: basis (eigensolver), Q/K pass, encode launch
    fp8pv/            the FP8-PV kernel and its preparation chain
  sm120/          RTX PRO 6000
    ptx/              inline PTX of the family: shared.py, fp8pv.py, nvfp4pv.py
    prep/             preparation of Q and K: basis (eigensolver), Q/K pass, encode launch, chain
    nvfp4pv/          the NVFP4-PV kernel and its preparation chain
    fp8pv/            the FP8-PV kernel and its preparation chain
```

- A family package exports `DEFAULT_PV`, `DEFAULT_QK`, `pv_formats`, `qk_formats`, `max_comp_channels`,
  `min_seq_len`, `workspace_size`, `prepare`, `attention` and `basis`, takes resolved arguments from `api.py` (the
  compensation of a call as one record, `inputs.Compensation`) and dispatches on the PV format to a kernel package.
  Its `layout` lists the buffers of a call in their order in the workspace; `workspace_size` and `prepare` share it.
- The module docstrings describe the schedule of each kernel and the passes of its preparation. A long kernel body
  is a sequence of named steps that share a `State` object (`common/state.py`).
- Inline PTX is in `common/ptx.py`, `tcgen05/ptx.py` and `sm120/ptx/` only: operations the DSL does not offer in
  the form a kernel uses, and operations of the hot loops that the kernels keep as PTX. Every wrapper goes through
  the emitter of `common/ptx.py`.
- The `cutlass.experimental.primitives` imports are in `common/dsl.py` only: a DSL release without one of them
  fails there, on import.

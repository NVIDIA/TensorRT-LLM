.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Low-latency decode experiments
==============================

With the original grouped runner, the **single-device routed MoE call** saved a paired median of **4.401416 µs per call at M=1** and **1.703251 µs at M=4**, where M is the number of input rows. These are savings, not absolute runtimes. The routed BF16 outputs, FP8 activation codes and FP32 scale words were bitwise identical across 16 numerical cases. In the whole-model follow-up, all 10 corresponding request positions matched across the control (A), candidate (B) and restored control (A′). The drift was **within** each arm: repeated requests in A, B and A′ did not reproduce the same natural speculative decoding work. The candidate also had a different device-memory quota from both controls. **There is no comparable end-to-end speedup or benchmark score.**

This directory is a set of alternatives for an experimental copy of `TensorRT-LLM PR 23349 <https://github.com/NVIDIA/TensorRT-LLM/pull/23349>`_, revision ``b6155672f2fe81d47a8e239121daf13e201f6465``. Nothing registers a model, installs a library or changes a serving default. Do not apply the patches as a series to the library. The file names in patch headers refer to **isolated copies**, not to production paths. Only the explicitly named resident diagnostic chain is cumulative.

Reading the evidence
--------------------

* **Device** means an aggregate from an earlier device measurement of the historical implementation. **Caller** means delivery for a constructed request, not a production workload percentile. **CPU** means a layout, arithmetic or host comparison. **Analysis** means a trace or a counterfactual, not a treatment measurement.
* **Delta** means reviewed edits against a named preimage. **Original addition** means a new-file patch preserves the experimental source bytes. **Reference** means independently written or adapted code showing the method; it is not the historical measured executable. All results below are sanitized restatements. No new device or model experiments were run to prepare this directory.

MoE and speculative decoding
----------------------------

.. list-table:: Independent alternatives
   :header-rows: 1

   * - Method and object
     - Reproduction dependency and evidence
     - Negative result or exclusion
   * - **Tiny TP1 front:** ``moe/tp1-front/tiny_front.patch`` (original addition); ``front_probe.cu`` (reference adapter in the same directory).
     - SM103, PDL, BF16 input, 256 experts, top-8, hidden 2048, full FP8 FC1 bank [256,1024,2048]. One CTA builds all route maps; one CTA per row quantizes 128-element groups. Only real winners' FC1 prefixes are hinted. Device: the historical comparison in the opening paragraph included the router, front and unchanged native grouped runner. Timing divided event time by eight routed calls per graph and the replay count; both controls used the same tactic.
     - The adapter alone does not call FC1/FC2 and uses independent quantization and softmax helpers. It has not inherited the historical parity or timing. Partial or sharded banks, other row counts, or mismatched scales are not admitted. No measured HBM traffic.
   * - **Shared-weight prefetch:** ``moe/tp4/weight-prefetch.patch`` (delta). **Incoming edge only:** ``controls/alternatives.json``.
     - Frozen TP4 expert source; four verification rows and four shared slices. Issue independent 16 KiB L2 hints on immutable gate/up and down weights before the existing wait. Device: the rank-local 40-pair router/expert graph favored the hint. The edge ablation used the *same prefetched source* on both sides.
     - Do not read new logits, activations or workspace before the dependency wait. Disabling only the incoming programmatic edges lost all six timing groups. A hint is not a cache hit. The model comparison lacked reliable device intervals.
   * - **Ordered expert union:** ``moe/tp4/ordered-union.patch`` (delta).
     - Same TP4 source, 32 winner slots. Warp ballots rank unique experts in ascending order and retain the inverse slot per row. Device: the rank-local graph favored this method. The delta shares the existing fallback instead of copying it.
     - Per-row fixed slots change the accumulation order when another row adds an expert. Integer-set equality alone does not establish BF16 equality.
   * - **Lane-head routing:** ``moe/tp4/lane-heads.patch`` (delta). **Two experts per CTA:** ``moe/tp4/router_pair.py`` (separate Triton front).
     - The first sorts each lane's eight packed integer keys and advances only the winner. The second shares one set of activation loads across two router dots; it uses the public baseline scale and dependency-wait helpers. Device: neither historical method passed its rank-local timing gate.
     - Preserve score-bit ordering, lower expert ID on a tie, BF16 logits and [group,row] scales. Fewer loads or CTAs did not ensure a win. Do not combine these with the ordered-union or prefetch arm when attributing a change.
   * - **Omit positive-zero partials:** ``moe/tp4/zero-partials.patch`` (delta).
     - Frozen TP4 source and workspace header. Only an absent row's entirely positive-zero warp slice may skip its spill. Read the exception mask after the original fence. Device: slower in all six timing groups.
     - Signed zero, NaN payloads and mixed slices must spill; the logical byte saving does not include mask traffic and is not measured bandwidth.
   * - **TP1 resident producer and parity:** ``moe/resident/producer.patch``, ``expert-rounding.patch``, ``slot-witness.patch``, ``activation-arithmetic.patch``.
     - Full, unrepeated [E,H,512] down bank, four channel blocks per expert. Store [row,slot,block,H] FP32 partials, then finish on the same stream. Compare final-only rounding to per-complete-expert BF16 rounding, then expose IDs/weights to localize differences. The last patch defines the independent 2 x 2 SiLU and divide/reciprocal variants. Device: equal route weights did not give identical outputs; slot instrumentation reproduced the differences.
     - Per-block and final-only rounding both fail cancellation examples. Neither alternate activation expression nor the combination restored parity. A resident result is not a tiny-front result. No speed claim while parity fails.
   * - **Draft hidden-ahead:** ``draft/hidden_ahead.py`` (reference).
     - PyTorch streams. Hoist the hidden-side norm/projection only; join the existing token-dependent embedding projection after both are ready. Create one helper per forward; verify four rows first, then one row twice. Analysis of original graph timing only.
     - Require the same hidden object, correct stream lifetime and a three-step natural greedy draft. Do not hoist the token-dependent branch, reuse across replays, or use with tree/guided/rejection sampling. Original hidden work often finished before its peer; there was no measured candidate speed.

Sparse attention, recurrent layers and communication
---------------------------------------------------

.. list-table:: Methods and limits
   :header-rows: 1

   * - Method and object
     - Reproduction dependency and evidence
     - Negative result or exclusion
   * - **One-submit QSA metadata:** ``attention/one-submit/metadata.patch`` and sibling ``q4_one_submit.py`` (delta and Triton kernel).
     - Three independent program ranges populate the main page table, draft page table, and four mapping fields for one four-row verify. Read both live tables every invocation. CPU interpreter and historical device numerical checks; two constructed lengths passed the caller condition, the longest did not. The published adapter declines shared storage conservatively.
     - No page-number reuse across steps. Keep negative page sentinels, distinct pool/scales and mathematical floor for negative positions. Not for a draft-loop or cross-attention step. Not the steady-prepare treatment below.
   * - **Steady prepare:** ``attention/steady/metadata.patch`` (alternative delta); ``controls/steady_lengths.py`` (separate host integer plan).
     - Same frozen QSA metadata. The existing steady stager owns the current device KV length. Refresh prompt, both full page tables and recurrent state; separate the host snapshot from expandable paged capacity. Caller: a matched natural-request comparison cleared the drift gate at three prefixes, without comparable independent device timings. The scalar position plan was only host-tested.
     - If the runtime length is 20 and two tokens are reserved, capacity is 22, not the length. Never let the next write mutate a previous snapshot. The separate trace screen did not complete; no formal P90.
   * - **Four-query/one-KV-head split/merge; empty tiles; output gate:** ``attention/reference/sparse_decode.py`` (reference).
     - For BF16, head dimension 256, 32-token pages, 2051 selections and 1/4 rows, compare the generic Triton pair with a publicly implemented split-K/merged-gate pair. Empty partitions contribute zero mass. A gate-only arm changes the merge, not the split, and first rounds attention to BF16. Historical numerical comparisons identified a stock/reference holes failure; both controlled arms later shared the correction.
     - Empty-first then valid must not become an all-zero row. Also test all-empty, target/draft and gate on/off. Correcting the recurrence passed the numerical suite, not the natural-work/timing gate. Gate-only was not device-timed on its own.
   * - **Exact distributed sparse selection:** ``striped_topk`` in ``attention/reference/sparse_decode.py``.
     - CPU reference for a four-rank replicated logical index: stripe 64-anchor tiles, send up to 512 score-bit/global-ID pairs per owner per row, merge by score then *higher* global ID, emit ascending logical IDs with padding. Use the public expansion and draft snapshot consumers unchanged.
     - One owner can hold all 512 winners. Sending only 128, using local IDs, choosing the lower ID on ties or reusing stale page maps gives different selections. No distributed device timing.
   * - **GDN input projection, tail tile:** ``recurrent/tail_projection.cu`` (independent scalar CUDA control).
     - Compare 16- and 32-column tiles at M=4, N=3088, K=2048. The last tile has 16 real gate columns. Device: a separate optimized implementation saved about 5.88 µs over **30 complete producer/projection/convolution chains on the slowest of four ranks**, not per projection. The scalar sample does not recreate the measured GEMM.
     - A three-pointer launch cannot stand in for a runtime ABI with dynamic row metadata. Compiling or halving the grid is not proof of correct arguments, identical gates or faster delivery. Do not reuse a prebuilt module.
   * - **GDN replay fold:** ``recurrent/replay_fold.py``. **Gated norm into output projection:** independent rebuild below.
     - The first adapter keeps the same replay state but allows convolution and sigmoid-gated normalization to run inside replay; supply compatible public callbacks. Device: rank-local fold won, the natural model comparison did not. The second is a different fusion: compute the original head normalization and BF16 rounding inside the output GEMM's activation-loading prologue.
     - Compare state and accept/rollback across changed-input replays, not just one output. Folding the output projection can duplicate the same normalization across output CTAs: the historical corrected-context operator lost all timing pairs. It was not a faster recurrent update.
   * - **Steady prepare plus GDN input projection:** last contrast in ``controls/alternatives.json``.
     - Caller: both together versus restored stock, not four independent arms. Short and middle prefixes cleared the drift gate; the longest did not.
     - No attribution to either constituent, no sum of their gains and no accepted model-wide result.
   * - **First hyper-connection projection, tensor-map weight load:** ``recurrent/hc_weight_layout.py`` (reference).
     - Rebuild with the public CUDA tensor map API. BF16 extent [8,128,8,384], byte strides [16,2048,16384], box [8,129,1,24], no swizzle. Use origin [0,0,2*stream+half,24*chunk]. Allocate the shared padding and account for 49,536 transfer bytes. Device: the historical first-projection plus mix operator failed its timing gate for both row counts.
     - A flat copy from the first row reads the wrong rows. The extra eight words per shared row must be zero-filled; fewer issued copies did not make the observed chain faster.
   * - **Publish rounded expert output into four-rank reduction:** ``collectives/bounded-publish.patch`` (delta to named control and project protocol header).
     - Four rows; identical folded expert/collective rank mapping. Publish the already rounded BF16 packet and retain the local copy in registers, then accumulate in rank order in FP32. Earlier all-slot reread and unbounded prototypes are not separate outputs. Device: retrospective numerical readback passed; the bounded version took about **24.55 µs longer per eight chains**, slowest rank, zero of six groups won. The original evidence-collection gate remained incomplete.
     - Before launch require multicast support, the exact shared ring, matching generation on all ranks and all 36 clusters simultaneously resident on each device. Preserve triple-buffer clear/advance and bounded waits. Early launch or rank reordering is not a valid optimization.
   * - **Poll only pending peers:** ``collectives/ready_order.py`` (standalone finite CPU model).
     - Contrast reread-all, serial and per-peer pending masks with a four-word dirty test. Reuse complete packets only within the current generation. CPU: fewer reads are possible with the mask without delaying completion in synthetic schedules.
     - One clean word is not a ready packet. Serial waiting can finish later; live retry counts, memory visibility and GPU time were not established.

Vocabulary and scheduling
-------------------------

.. list-table:: Methods and limits
   :header-rows: 1

   * - Method and object
     - Reproduction dependency and evidence
     - Negative result or exclusion
   * - **Lossless packed BF16 weights:** ``vocabulary/packed/encode.py``, ``tile_words.cuh`` and ``packed_head.cu`` in that directory.
     - Keep a literal sign/mantissa byte and a 4-bit exponent code per weight in eligible 256-word tiles; otherwise store raw words. The 32-bit index uses a base exponent and a 32-byte offset unit. Compare the packed and plain modes of the *same* output-head loop. CPU: exact round trip of the original words. Historical offline code generation, no device latency.
     - Include index and raw tiles in byte counts. NaNs, subnormals and signed zero must survive by bits. Exact stored words do not prove the same logits as a different production GEMM reduction.
   * - **Greedy draft shortlist:** ``vocabulary/bounds/integer_proxy.patch`` and ``bf16_proxy.patch`` in that directory (two independent original additions).
     - POSIX C++17, round-to-nearest, FP32 FMA then BF16 output. Per 128-wide group use signed INT8 codes with power-of-two scale. Retain every row whose upper bound meets the largest lower bound; recompute survivors from original BF16 weights, including all ties. The BF16 proxy arm also bounds input quantization and compares scale-only with scale-plus-norm intervals. CPU feasibility only.
     - Zero input ties the whole vocabulary; pruning may cost more bytes than the dense scan. Proxy embeddings are not model draft hiddens. No sampling, logprobs, TF32/reduced-precision guarantee or device timing.
   * - **Full-vocabulary gather and widen:** ``vocabulary/gather_widen.cu`` (reference).
     - Keep the TP4 projection and AllGather. Read BF16 [rank,row,local vocabulary], write FP32 [row,rank,local vocabulary] directly. Four rows and 62,080 columns per rank. CPU bit-layout comparison, not device timing.
     - A reshape alone interchanges row and rank. A local argmax is not a replacement for full logits or arbitrary sampling.
   * - **Overlap scheduler and serving frontend count:** separate contrasts in ``controls/alternatives.json``.
     - Compare stock to the overlap-disabled executor, or eight attached frontends to one. Verify the loop that actually executes and keep buffer capacities, postprocessing and stream interval equal.
     - Scheduler capacity differed; the frontend pair did not finish. Neither justifies changing a default. The config file describes contrasts, not a deployable service.
   * - **Host launch, publication, request coverage and prefill chunks:** analysis only.
     - Measure before/after launch on the same rank; distinguish replay span, host preparation, caller delivery and first-to-last response interval. Holding generation cadence fixed and advancing both endpoints equally saves no ITL. A prompt-minus-cache chunk count is a hypothetical schedule, not measured prefill time.
     - Do not sum rank times, equate an empty profile interval with removable work, or use prompt-length coverage as a dispatch rule. The unprofiled host observer did not yield a comparable speed. No workload or profiling payload is included.

Reproduce the source checks
---------------------------

Start with a **separate, empty scratch directory per alternative**, the public revision above, Git and Python 3.11+. The named files below are from the public project, not installed or image-extracted copies. Use dependencies distributed for the public project under their own terms. A historical revision is a source identity, not permission to restore removed third-party code. If a public dependency or an approved equivalent is unavailable, use the independent reference instead or leave that path unbuilt.

The FP8 expert source is under ``tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/csrc/``. Use ``git show REV:path`` in a local public checkout to obtain the individual preimage. ``REV`` denotes the full revision above. In the table, ``apply`` always means apply to the *scratch copy*. Check with ``git apply --check PATCH`` there first. No index, build or GPU is needed. ``P`` in the example below denotes this example directory, not the TensorRT-LLM checkout.

.. list-table:: Exact preimages
   :header-rows: 1

   * - Patch(es)
     - Files to prepare in scratch before checking
   * - Each of the four ``moe/tp4/*.patch`` files separately
     - ``fp8BlockMoeTpb.cu`` from the public csrc directory, SHA-256 ``64d61994f4089d353b58344a654eeb8e7dce1d999ff9b44891a95b3a6eeb2d84``. Never stack the four.
   * - ``attention/one-submit/metadata.patch`` **or** ``attention/steady/metadata.patch``
     - ``metadata.py`` from ``tensorrt_llm/_torch/attention/backends/sparse/qsa/``, SHA-256 ``35bb1c00b4067d17b108c660baa2965ff5c6e4f1afb346f198cd0f741c6ac547``. One-submit also needs its sibling ``q4_one_submit.py`` in the equivalent isolated Python package. The steady treatment does not import it.
   * - ``moe/resident/producer.patch``
     - Generate ``resident.cu`` with ``python3 -IB "$P/moe/operator_seed.py" resident fp8BlockMoeTpb.cu > resident.cu``. This is an unlinked producer preimage, not a full library.
   * - ``moe/resident/expert-rounding.patch``, then ``slot-witness.patch``, then ``activation-arithmetic.patch``
     - ``resident.cu`` after the preceding patch, starting at **producer**. The first tests per-expert rounding; the next adds diagnostic workspace; the last consumes that layout. The four arithmetic modes are alternative builds, not additional forward paths.
   * - ``collectives/bounded-publish.patch``
     - Generate ``collective.cu`` with the same seed helper in ``collective`` mode. Also place the public project's ``cpp/tensorrt_llm/common/lamportUtils.cuh`` at ``tensorrt_llm/common/lamportUtils.cuh`` within scratch, SHA-256 ``685968d35cfca0e23b1e26628ae2ca650e000ee507a4daa007be393734efba55``. Its small timeout hunk is part of the same patch. Do not use the resident preimage.
   * - ``moe/tp1-front/tiny_front.patch``, ``vocabulary/bounds/integer_proxy.patch``, ``vocabulary/bounds/bf16_proxy.patch``
     - New files: their destination must not exist. The header materializes as ``tiny_front.cuh`` beside ``front_probe.cu``. Each scanner materializes as its own ``.cpp`` file. Format adapters, not these preserved postimages.

Implementation dependencies
---------------------------

* **CUDA:** use a publicly distributed Toolkit supporting ``sm_103a``, PDL, cluster launch and tensor maps; public project headers as required. A stand-alone front build can compile ``front_probe.cu`` as a CUDA C++17 translation unit after materializing the header. No SDK header, driver binding, object, linked runner, private compiler input or binary is provided. For a runner comparison, keep the grouped runner and its FP8 tactic identical in A/B, change only its input preparation, and verify all six permutation/CTA tables, scale words, final output and changed-input replay. Do not infer executed nodes from a successful host call.
* **Attention/GDN:** use public PyTorch/Triton compatible with the frozen APIs; the one-submit offline code-generation record used Triton 3.8.0. Rebuild a sparse split/merge comparison against a public implementation with the shapes above. Use the *same* empty-partition correction on both sides. For a gated output projection, retain the baseline reduction order across the 128-wide head, sigmoid gating and BF16 materialization before the dot; compare with the two separate public operators. For the optimized GDN input projection, use a licensed public GEMM, generate its interface locally and validate actual argument layouts, per-row strides, final 16 columns and PDL graph edges. A reference that uses a scalar dot or a different ABI is not a drop-in optimized kernel.
* **Vocabulary:** packed weights are generated by the reader, never supplied. The two CPU shortlist programs accept a caller-owned little-endian row-major BF16 matrix [248320,2048]. Their positional arguments are an already-open file descriptor and a byte offset; the BF16 proxy also takes the embedding matrix's byte offset in the same file. Use finite inputs and ``FE_TONEAREST``, without fast math. The independent tests need neither a matrix file nor a checkpoint.
* **CPU checks:** ``python3 -IB tests/test_contracts.py`` checks synthetic counterexamples with the standard library. These are not model experiments. Source applicability, syntax and CPU contract checks do not certify device compilation, progress, bitwise model parity or serving performance.

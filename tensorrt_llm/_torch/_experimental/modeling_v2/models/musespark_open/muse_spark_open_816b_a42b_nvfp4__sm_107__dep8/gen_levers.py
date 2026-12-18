# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen levers: verify-step speed levers of the DFlash gen side, each on only when named.

A gen lever is not a fast path (the contract of ``levers``' lossy levers): it is in no
``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS`` composition and no ``Plan``, so the plan, the
composition log line and every gate of the accepted compositions are the same with or without it.
It is on only for a deployment whose environment names it::

    MUSESPARK_OPEN_DEP8_GEN_LEVERS=<lever>[,<lever>...]   unset or empty: no gen lever
    MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_MIN_REQUESTS=<int>  global_verify_split_kv's fewest sequences (2..; default 6)
    MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_RING=<int>          its one-term (E4M3 Q) ring depth in pages on sm107
                                                           (multiple of 4; 16);
                                                           sm103 keeps its table's 20 (the INFO line says so)
    MUSESPARK_OPEN_DEP8_SWA_TC_MAX_REQUESTS=<int>          swa_tc_decode's most sequences (22..40; default 32)

The levers (lossless in kind: no new low-precision format; the lossy levers
live in ``levers``):

* ``global_verify_split_kv`` (``kernels/global_verify_split_kv``): on the 16 global layers'
  pure decode steps of ``MIN_REQUESTS`` (6) or more requests under DFlash (verify steps of 8 query
  rows per request) the built-in attention runs with its trtllm-gen decode FMHA call intercepted
  and replaced by ``multi_request_split_kv`` (the sm_107 TEP target's CuTe tcgen05 kernel,
  served on its verify steps, copied at 16 KV heads) on the call's own E4M3 Q, pool view, block
  tables and lengths. Not bitwise the built-in FMHA (E4M3 P at the built-in's 448 scale against the
  exact running maximum, fp32 partials and combine; the verify call's K/V append and Q
  quantization run flashinfer's generation preprocess). DFlash
  (``dflash7``) deployments only: named elsewhere it raises. Installed at construction (its kernel
  builds compile before any capture), collectively over the TP group like a construct fast path.
* ``swa_tc_decode`` (``kernels/swa_tc_decode``): on the 46 sliding-window layers' pure decode steps of 22..32 requests
  (``MUSESPARK_OPEN_DEP8_SWA_TC_MAX_REQUESTS`` raises the most to 40) under DFlash the built-in attention runs with its
  trtllm-gen decode FMHA call intercepted (the stand-in of ``global_verify_split_kv``) and replaced by
  ``SwaTcDecodeKernel``, a tcgen05 kernel of one CTA per (request, KV-head pair) over the request's 2,048-key window,
  two CTAs per SM (GB300 one-layer graph replays at 20k-key contexts: 22 requests 33.1 -> 30.5 us, 30 41.8 -> 31.5 us).
  Not bitwise the built-in FMHA: accuracy-gated (error against an fp64 attention no worse than the trtllm-gen kernel's
  at every measured batch of the default range; 34..38 requests: 25 % faster, 0.007..0.056 % above it; GSM8K + natural
  acceptance length in a full run before it is enabled). Steps outside the range run the built-in call
  unchanged. GB300 (sm_103) and DFlash (``dflash7``) only: named elsewhere it raises. Installed at construction (the
  kernel compiles before any capture), collectively over the TP group.
* ``a2a_verify_256``: the MoE rounds of 129..256 tokens per rank (DFlash
  verify steps of 17..32 requests x 8 rows) run the target's one-hop a2a protocols (``a2a_stack``
  20..256, ``a2a_decode``'s v2 1..256) instead of the stock dispatch + ``a2a_context_combine``.
  The kernels, their regions and buffers are always built for 256 tokens per rank (this layout,
  bitwise equal to the 128-token one on 1..128-token rounds: EP4/EP8 op matrices); without this
  lever the protocols take rounds of at most ``A2A_DEFAULT_MAX_TOKENS`` (128) tokens per rank,
  the envelope before this lever.
* ``a2a_bf16_rows`` (read by ``a2a_decode``'s install): the two BF16-expert layers' rounds (8,240 B dispatch rows: BF16
  hidden 4,096 + ids + scales, wider than the v2 LL row's 4,096 B of payload) run the v2 protocol with its
  fence-protocol dispatch (``a2a_v2_dispatch(ll=False)``) and the v2 pull combine instead of the stock prepare /
  dispatch / sanitize kernels and the stock or persistent combine. Same receive layout and the same combine reference
  as the stock round (bitwise, the op matrix). Rounds within the protocol's envelope only (1..128, 1..256 with
  ``a2a_verify_256``). Measured served cost of the stock path at the DEP8 gen-only shape (B 24 / rank):
  1.3 ms per step median, 2.6 max rank, for the two layers.
* ``drafter_arena_inplace`` (``ops/spec/arena_relocate``): the DFlash drafter's windowed (VANILLA)
  context arena keeps each generation slot's window in place and moves a per-slot column offset,
  instead of shifting every slot's whole 2,064-column window left every verify step
  (``speculative/dflash.py`` ``WindowArenaInplace``); a slot's storage gets ``ARENA_RUNWAY``
  spare columns and is relocated to column 0 by ``arena_relocate`` when its offset passes them.
  The drafter reads the same values at the same relative columns through a one-column-stride
  view: bitwise the shifted arena's drafting. DFlash (``dflash7``) deployments only: named
  elsewhere it raises. Engages only on a windowed arena (``TRTLLM_DFLASH_WINDOWED_CTX_ARENA=1``,
  VANILLA drafter attention); otherwise the engine logs a warning and keeps the shifted arena.
* ``prep_rows``: every layer's pre-attention prep (the catalog ``preattn_prep``, already this
  target's at every row count) runs its 16-rows-per-program kernel from 33 rows on
  (``row_kernel_min_rows`` = the catalog's ``VERIFY_ROW_KERNEL_MIN_ROWS``) instead of from 513:
  the per-(row, head) grid of a 208-row verify step is 30k one-warp programs. The two kernels
  compute every row bit for bit alike (the catalog cells and its kernel-switch test).
* ``route_fused``: the MoE routing of steps above 128 rows (DFlash verify steps of 17..32 requests; this
  target's ``fast_route`` band ends at 128) runs the image's own fused ``_full_routing_kernel`` in its
  Torch-order mode (the built-in switches ``MUSESPARK_OPEN_FULL_ROUTING_ALL_BATCHES`` /
  ``_TORCH_ORDER``, set per routing method here) instead of sigmoid + bias, ``torch.topk(sorted=False)``
  and ``_routing_weights``: the same expert ids in the same order and the same weights, bit for bit
  (its route benchmark), in one launch.
* ``router_pool_overlap_512`` (construct): ``router_pool_overlap``'s band (the router and top-8 on the side
  stream beside the pool and pre-expert quant) from 1..128 to 1..512 local rows (``moe.OVERLAP_LARGE_MAX_ROWS``),
  so DFlash verify steps of 17..64 requests overlap them too, as the built-in does under the
  ``MUSESPARK_OPEN_LARGE_PREPARE_OVERLAP`` (inert there under DEP8). Placement only: the same kernels on the
  same rows, bitwise the one-stream chain. Needs the ``router_pool_overlap`` fast path (raises otherwise).
* ``router_fused_sum`` (construct, after ``router_bf16x3``): the flat chain's router above its small band (33..512 rows
  on sm103: DFlash verify steps of 5..64 requests) runs the TEP target's ``ops/moe/router_gemm`` -- the same CuTe
  BF16x3 GEMM and split count, its split-K sum and the metap scale in ONE PDL kernel -- instead of
  ``router_bf16x3_large`` (the GEMM, a Triton reduce, then a torch multiply). Not bitwise ``router_bf16x3_large`` (the
  scale is applied inside the sum's FP32 tree); same error class (128 / 192 / 256 rows: max |err| /
  max |logit| 1.7e-7 / 2.5e-7 / 2.8e-7 vs 1.7e-7 / 2.7e-7 / 2.8e-7, every row's top-8 equal to float64's).
  Rows outside 9..512 keep the served ops.
* ``router_tail`` (construct, after ``router_fused_sum`` and ``route_fused``; ``ops/moe/router_tail``): in the band
  where the flat chain's router is the TEP ``router_gemm`` (above ``_d8_router_large_above``, 33 on sm103, up to 512
  rows) and its routing is ``fast_route`` (<= 128 rows) or the Torch-order fused routing (above), the GEMM's split-K sum
  x the metap scale, the top-8 and the BF16 scale cast run as ONE kernel instead of three (``Dep8MoE._d8_route``):
  bitwise the served chain (62 layers eager + graph; its test), a shorter tail on the router side stream that the
  dispatch waits for. Refuses a layer without router_fused_sum / route_fused, or whose
  routing scales are not BF16.
* ``router_staged`` (construct, after ``router_tail``; ``ops/moe/router_gemm_staged``): in ``router_tail``'s
  ``router_route``, the router GEMM calls of 129..256 rows (two 128-row tiles; ``router_tail.staged_takes``) run the
  staged build of the same CuTe BF16x3 GEMM (``Sm100BF16x3RouterGemmStaged``: the same tile,
  pipeline, K tiles per CTA, MMAs and per-element add, the partial tile leaving through shared memory as one bulk copy
  per row, the CTA's weight tiles loaded before ``griddepcontrol.wait``): the same partials bit for bit, so the same
  logits, experts and weights (28 cases x 4 builds). Beside the pool GEMM + pre-expert quant this shortens the
  router's exposed time per layer, which the dispatch waits for on the router side stream. Refuses a layer
  without ``router_tail``.
* ``prep_append_fold`` (construct; ``kernels/prep_append_fold``): on a pure decode step of 2..128 requests of up to 8
  rows each, every layer's ``preattn_prep`` runs as the TEP target's ``multi_request_prep_append`` -- the prep plus
  the K/V append, the E4M3 query, the FMHA scale words and the cumulative query lengths in ONE launch -- and the
  built-in generation preprocess (``computeSeqAndPaddingOffsets`` + ``applyBiasRopeUpdateKVCacheV2``) stands down for
  that call (TEP ``attention_forward.eliding``; a call that does not match what the prep wrote runs the real preprocess,
  which rewrites the same bytes). Bitwise on served state (a graph-shadow run: 0 live-owned differences
  over 70,180 calls; only the shared CUDA-graph padding dummy's page differs, racy in the built-in path too), with a
  padding-page guard that raises if a padding row ever writes a live request's page (needs ``gen_pad_route``'s real-row
  word).
* ``sm103_expert_stack`` (load, ``load_gen_levers``; sm103 only): the gen role's form of the composition's
  ``expert_tactics`` + ``a2a_stack`` on GB300, where the sm103 composition excludes both (modeling.py
  ``SM103_EXCLUDED_PATHS``) so that the ctx role, which shares the composition key (its config carries DFlash), keeps
  its own expert tactics. Installs ``weights.install_expert_tactics`` (the device's table, ``EXPERT_TACTICS_SM103``,
  checked at load) and ``weights.install_a2a_stack`` (the one-hop dispatch, prerouted experts, finalize push and
  polling combine on the 60 NVFP4 layers' rounds of 20..256 tokens per rank with ``a2a_verify_256``), both collective
  and idempotent, after the plan's load-hook fast paths (``a2a_decode`` is installed). Value-exact (a payload word equal
  to the dispatch sentinel arrives as 0); EP8 op matrix ALL PASS. Refuses on any other SM.
* ``a2a_dispatch_tok`` (load, after ``sm103_expert_stack``): every a2a_stack round's dispatch
  runs on the token grid (``lxm_dispatch_tok_kernel``: rmax CTAs, each over the ep peers) instead of the rmax x ep
  grid -- the same global writes (LX rows, routing metadata, combine tables), token c's within-source ranks computed
  once, the histograms polled once per CTA, one wave. Bitwise on the EP8 op matrix (5 cases: LX views, metadata,
  FC2 rows, combine output). Needs the a2a_stack protocol installed (refusal agreed).
* ``a2a_dispatch_lean`` (load, after ``a2a_dispatch_tok``): the token-grid dispatch's LEAN
  instantiation (``lxm_dispatch_tok_kernel<..., LEAN = true>``, EP8 ``<8, 32>`` and EP16 ``<16, 16>``): the same global
  writes and values; the receive side issues the polls of a group of ``LEAN_RX_BATCH`` (4) sources before testing any
  (the served loop pays one load round trip per source), the histogram chunks of a META thread together, and the
  second META pass's id loads next to the first's. Needs ``a2a_dispatch_tok`` (every a2a_stack protocol on the
  token grid; refusal agreed).
* ``expert_tactic_rows`` (load, after ``expert_tactics``): the dispatched-row spans named by
  ``MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS`` (``<first>-<last>:<tile>,<config>``, ``;``-separated) take that
  tactic instead of their tuning bucket's, on every flat MoE layer (``ExpertTactics.overrides``; the one-hop
  dispatch's metadata and the expert call both read ``tactic(rows)``). For the decode hump of 9..15 requests
  per rank (bucket 64 names tile 16 up to 1,016 dispatched rows). Checked at load on every rank, refusal
  agreed: each pair listed by the runner at every multiple of 8 in its span and its tile one the dispatch
  writes. Lossless only for a pair measured bitwise the bucket's tactic at those rows (the lab bench); the
  lever does not check bits.
* ``cute_fc1`` (load, after ``sm103_expert_stack`` / ``expert_tactic_rows``): every a2a_stack round at tile 128
  runs FC1 (gather + NVFP4 grouped GEMM + SwiGLU + NVFP4 requant) on the SM100-family CuTe DSL kernel (MMA (128, 256),
  cluster (1, 1)) reading the dispatch's own CTA tables and ``p2t`` (runner top_k 1: ``p2t`` is the kernel's
  permuted-to-row index), into the stack's ``gemm1_output`` buffers, and FC2 on TRTLLM-Gen's kernel of the same config
  (prerouted glue ABI 2, ``run_gemm2``). Bitwise the served [128, 5] FC2 rows; on one B300 the CuTe FC1 is no slower
  than TRTLLM-Gen's on a cold rank and 7-20 us faster on a hot one (the lockstep pace). Optional
  ``MUSESPARK_OPEN_DEP8_CUTE_FC1_MIN_ROWS`` (rows below keep the served experts) and
  ``MUSESPARK_OPEN_DEP8_CUTE_FC1_CHECK=N`` (bitwise check of the first N eager rounds against the served experts;
  a mismatch raises). Kernels/buffers: ``kernels/a2a_stack/cute_fc1.py``, ``ops/moe/cute_fc1_prerouted.py``.
* ``cute_fc1_early_release`` (load, with ``cute_fc1``): the CuTe FC1's SwiGLU epilogue frees the overlapping
  accumulator (MMA N 256: two 256-column buffers 48 columns apart) right after loading the one 64-column subtile that
  holds the overlapped columns, instead of after a whole subtile pair (after both pairs in phase 0), so the next
  tile's MMA no longer waits on the epilogue (``BlockScaledContiguousGatherGroupedGemmKernel.early_acc_release``).
  Only the release moves: every FC1 output byte and block scale is bitwise the default kernel's. One GB300, DEP16
  decode call, cold weights: FC1+FC2 -6.3 us at 41 tiles (hot rank), -5.9 on the real hottest-rank routing, -1.4 at
  16 tiles, -1.0 at 12 (never slower).
* ``bf16_expert_tactics_gen`` (construct): the two BF16-expert layers (0 and 61, the built-in MoE call through
  FlashInfer's TRTLLM-Gen BF16 MoE) run their decode call at the tactic ``GEN_BF16_EXPERT_TACTICS`` names instead of
  the untuned fallback (the tile-64 ``bmm_Bfloat16_..._t128x64x128`` kernel), through the ctx lever's scoped
  ``ctx_levers.Bf16ExpertTactics`` (only these two layers' own FlashInfer call sees it). The ctx lever's table starts at
  16,384 dispatched rows and refuses EP16; this is the gen table, measured at the DEP16 decode call (3,328 received
  rows, 16 local experts) on GB300. Optional ``MUSESPARK_OPEN_DEP8_GEN_BF16_TACTIC_CHECK=N``: the first N eager calls
  also run the fallback and compare every routed (token, slot) row bit for bit (a difference raises).
* ``drafter_conv_fused`` (``ops/spec/dflash2_block_conv``, the TEP target's entry copied): the DFlash 2
  drafter's block convolutions (4 per drafter layer, 20 per verify step) run as one Triton launch each
  instead of the image's torch chain of ~8 elementwise launches, bitwise (the op rounds where the chain
  rounds). Installed by replacing ``modeling_dflash.dflash2_grouped_conv`` (the module function every
  ``DFlash2BlockConv._convolve`` calls) for every call the op takes; others run the original. DFlash
  (``dflash7``) deployments only.
* ``drafter_topk_fused`` (``ops/spec/vocab_topk``): the DFlash 2 selector's top-16 over the drafter's full-
  vocabulary logits (``7 x B`` rows x 202,048 per verify step under attention DP) in two Triton launches
  instead of PyTorch's multi-block radix select; bit for bit ``torch.topk`` (values and indices, ties in its
  bitonic-sort order). Installed through
  ``speculative/dflash.py`` ``set_draft_topk``. DFlash (``dflash7``) deployments only.
* ``drafter_logit_fold`` (``ops/spec/vocab_topk``'s ``vocab_topk_fold``): the drafter's logit transform (FP32 copy,
  x multiplier, / softcap, tanh, x softcap: five passes over ``7 x B`` x 202,048 logits) folded into that top-16,
  which reads the head's BF16 output once and looks every value up in a 65,536-entry table that the drafter's own
  ``apply_draft_logit_transform`` computed for every BF16 bit pattern (built at the first eager draft step, never
  inside a CUDA-graph capture: a capture before it declines, logged once, and records the built-in path); bit for
  bit ``torch.topk`` of the transformed logits (the transform is elementwise). The selector's block logits are a
  fresh FP32 buffer it fills itself. Installed through ``speculative/dflash.py`` ``set_draft_logit_fold``; steps the
  fold does not take run the built-in transform. DFlash (``dflash7``) deployments only. The table is also built at the
  post-load walk (``prebuild_drafter_logit_fold``), before the warm-up and every capture: a served gen trace ran
  the built-in transform and the v1 top-k in every graph (the fold chosen, returning None: no table when the graphs
  were captured); a declined call logs its reason once (INFO).
* ``drafter_topk_v2`` (``ops/spec/vocab_topk_v2``; needs ``drafter_logit_fold``): that fold's first launch replaced by
  one that ranks the raw 16-bit radix keys of the BF16 logits two per word (no table load per logit), keeps the
  candidates at or above the tie group of a 16th-of-64-part-maxima threshold and keys only those through the table;
  the fold's merge launch unchanged. Bit for bit the fold (values and indices, tie order) for every input; the
  transform's tie groups are checked over all 65,536 keys when the table is built (a transform that fails declines
  to the fold, one WARNING). GB300: 80.4 vs 240.7 us at 224 rows. From ``MIN_ROWS`` (21)
  rows; fewer rows (or an odd vocabulary) take the fold. One INFO line per distinct row count names the path.
* ``drafter_ctx_hoist`` (``speculative/dflash.py`` ``set_draft_ctx_hoist``): on a generation-only step the
  drafter's context projection of the verify rows (``project_target_hidden`` of the K + 1 captured rows per
  request, ``precompute_context_kv`` at their step-start positions) runs on a side stream from right after the
  target's forward, overlapping the sampling and acceptance; ``prepare_1st_drafter_inputs`` waits for it before the
  first use. Neither call depends on the step's acceptance (it only masks and places their rows). Same calls on
  the same inputs: bitwise. DFlash (``dflash7``) deployments only.
* ``drafter_window_attention`` (``kernels/drafter_window_attention``, the TEP target's window ops called unchanged):
  the DFlash drafter's windowed block attention (``_dflash_flash_attention``, FlashAttention-2's
  ``flash_attn_with_kvcache``) runs ``dflash_window_attention_wide`` at 33..1,024 block rows and
  ``dflash_window_attention`` below, the query heads of a KV head in one tile and the splits bounded to the window;
  other calls run FA2. Not bitwise FA2 (error-gated against float64). Installed at load on the drafter
  instance (both load stages, idempotent; rank-local, no collective). DFlash (``dflash7``) deployments only.
* ``verify_fold`` (post-load; ``kernels/step_fold`` + ``ops/spec/verify_fold``, the TEP target's
  ``dflash_verify_fold`` design vectorized over the requests): on a generation-only verify step the
  strict acceptance, the forced override (counter, pool draw), the ``_seq_lens_cuda`` clone, the rewind and
  ``kv_lens_cuda += 1``, and ``prepare_1st_drafter_inputs``' integer values (bonus tokens, context lengths, query /
  context positions, offsets, embedding ids, the store's physical columns / write mask / slot rows / in-place window
  offsets) run as one launch after the built-in sampler, instead of ~57 launches (~45 on the sampling branch the context
  hoist's join waits for, ~12 after the join). The store's tensor statements (the hoist's join, the masked
  K / V scatter, the length and window updates) stay built-in. Bitwise every value and state the built-in writes.
  Re-classes the DFlash worker (rank-local, idempotent); the kernel is built at the first eager sampler call (the
  CUDA-graph warmup), never inside a capture. DFlash (``dflash7``) deployments with the dense (VANILLA) drafter arena
  only. Engages only where the built-in takes ``_sample_and_accept_draft_tokens_base`` (strict acceptance: greedy or
  exact-match sampled batches); a rejection-sampled step (``use_rejection_sampling`` on a non-greedy batch) runs the
  built-in methods. The written-out store ends in the built-in ``_commit_context`` (the dummy slot emptied every
  step).
* ``store_fold`` (post-load; ``kernels/step_fold`` + ``ops/spec/store_fold``; needs ``verify_fold``): on a
  folded step over the in-place windowed drafter arena, the store's tensor statements (the masked K / V scatter into the
  arena, ``_ctx_len += accepted`` and its clamp, the window base / offset advance and reset, the drafter's lengths and
  view rows, the ``seq_lens`` fill; ~35 launches, ~0.10 ms per step on the main stream after the hoist's join)
  run as three launches around the unchanged relocation op. Bitwise every live slot's arena columns and lengths; built
  with the fold kernel at the first eager sampler call. Its length kernel also empties the dummy slot (as the base
  commit does); that kernel change is gated until validated on a GPU (``STORE_FOLD_VALIDATED_ENV``; skipped with one
  WARNING).
* ``path_walk_tail`` (post-load; ``kernels/step_fold``, the TEP target's ``ops/spec/draft_path_walk_tail`` called
  unchanged): on a generation-only verify step with greedy drafting, the DFlash 2 selector's walk, the
  greedy draft argmax over the vocabulary, the KV-length rewind and the next step's input tokens run as one launch
  after the selector's own gate projection, codebook gathers and einsum, instead of the unary add, the per-position
  gather / copy / argmax, the ``[B, K, vocab]`` FP32 fill and scatter, the vocabulary argmax, the rewind and the
  next-token gather / concat (36 launches, 178 us per step on the critical path). Bitwise the built-in
  draft tokens, next input tokens and ``kv_lens_cuda`` (same FP32 add, torch's argmax tie / NaN / all -inf rules).
  Re-classes the DFlash worker (``llm.spec_worker``; rank-local, no collective, idempotent) and builds the walk kernel
  at install, outside any capture. DFlash (``dflash7``) deployments with a DFlash 2 selector only.
* ``dense_lt_algos`` (construct; ``kernels/dense_lt_algos``; GB300 only): PyTorch TunableOp, lookup only (tuning off,
  nothing recorded or written), loaded with GB300's cuBLASLt picks for the fused QKV+gate and the MoE pooler at 192 /
  232 rows (24 / 29 requests per rank at K = 7). Bitwise the served GEMMs on every in-file and off-file case checked
  (the four sites at 8..256 rows, drafter and vocab-head shapes, ``torch.matmul`` and ``F.linear``). 16 picks --
  also the pooler / QKV+gate at the rows of 27..31 requests per rank, the drafter gate_up and the vocab head
  (bitwise gated). Process-wide (one TunableOp table): gen role only; another device refuses.
* ``dense_lt_rows`` (construct, with ``dense_lt_algos``; ``kernels/dense_lt_algos.RESULTS_ROWS``; GB300 only): the same
  lookup-only table plus 17 picks at decode row counts ``dense_lt_algos`` leaves to the heuristic (a GEMM roofline:
  cold-operand TunableOp search over 8 x (16..32) rows and the head's 7 x (16..32), then a cold-weight A B B A gate,
  kept only when bitwise the served output and faster): qkv+gate, pooler and vocab head at 184 rows (23 requests
  per rank); o_proj and the drafter's qkv at 128..160 rows, the head at the drafter's 147..189. Bitwise the served
  GEMMs (the picks run no split-K). Refuses without ``dense_lt_algos`` (it extends that table).
* ``gen_pad_route`` (construct; attention DP only): under attention DP every rank's decode CUDA graph runs the
  busiest rank's batch size, the engine pads the others with CUDA-graph dummy requests, and their rows (identical
  hidden states) all route to the same eight experts: with unequal per-rank counts (a KV-weighted placement, any served
  gen) one rank's experts compute every rank's padding and the whole step waits in the combine. With the lever the
  executor writes the rank's real rows of each step (``(1 + max_draft_len)`` per real generation request, context
  tokens counted whole; an upper bound, the real rows are a prefix) into a device word right before the forward
  (``runtime_hooks.ForwardRowsWriter``), and every v2 dispatch (``kernels/a2a_decode``, ``a2a_v2.cuh``
  ``v2_routed_rows``) routes only the rows before it: a padding row is sent nowhere, its combine row is zero. No
  extra launch; every real row's routing, payload and result are unchanged (bitwise); an ADP-dummy-only rank routes
  nothing. Rounds on other protocols (the stock kernels above the envelope) are unchanged.
* ``step_staging`` (construct; ``kernels/step_staging``): the work between two decode CUDA graphs as at most
  two launches -- the sm103 TEP target's ``StepInputStaging`` (the prepare's host-to-device writes and device gathers
  recorded as descriptors and issued as one ``ops/runtime/step_commit`` launch after the prepare; the block offsets over
  the readable columns only) and ``SampleStoreWriter`` (the sampler store's four ``index_copy_`` and three host
  snapshots in one launch), imported unchanged, with the TEP target's attention-DP refusal replaced by the audited
  attention-DP prepare (``AdpStepInputStaging``; ``kernels/step_staging`` docstring). The same words at the same
  addresses (bitwise); a write the stager cannot take runs the built-in statement. Executor hooks
  (``RuntimeHooks.step_input_stager`` / ``sampler_store_writer``) the shell's ``runtime_hooks`` declares. Shadow arm
  ``MUSESPARK_OPEN_DEP8_STEP_STAGING_SHADOW=1`` (diagnostic): the built-in writes stay live and the recorded writes go
  to shadow storages, compared on the device every window. DFlash (``dflash7``) deployments only.
* ``softcap_fused`` (``ops/head/softcap``): the logits epilogue of ``MuseSparkOpenLogitsProcessor`` (the
  base processor's FP32 cast -- a non-vectorized copy of ``[rows, 202,048]`` -- then ``* multiplier``, ``/ soft_cap``,
  ``tanh``, ``soft_cap *``) runs as the one-kernel ``softcap`` op, bitwise the five-op chain on every BF16 value. Under
  DFlash the composition leaves ``fused_softcap`` out because the drafter scores its drafts through the target's head
  AND its logits processor (a parallel-draft mode hands the drafter the target's processor): bitwise, the op changes
  neither, so this lever brings it back for both calls of a verify step (target 8 x B rows, drafter 7 x B). The patched
  forward is the base processor's row selection and head call verbatim, then the op. Installed on the processor class
  (process-wide; the gen role only); a re-classed processor keeps its own path. DFlash (``dflash7``) deployments only.

``global_verify_split_kv``'s two parameters (only with the lever named; set without it, they raise): the fewest
sequences of a verify step it takes (the decision is per CUDA-graph batch size, at capture: the kernel needs 2, the
measured crossover at uniform 32k / 136k contexts is 6 / 2; with heavy-tailed contexts one long sequence on a rank of a
few requests is the case to take), and the ring depth of the served one-term build
(``multi_request_split_kv.configure``, the TEP target's ``split_kv_deep_rings``: 20 is bitwise 16 and -3..-7 % per layer
at 512k-1M contexts on sm107).

An unknown lever raises; nothing is silently ignored. A process with no gen lever named runs no
gen lever code and no collective here.

The memory levers (``mem_levers``; lossless: they move or drop bytes, never change arithmetic beyond the stated
class) give gen-rank memory back to the KV cache:

* ``free_stale_attn_scales`` (construct, ``construct_mem_levers``): the stale uint8 NVFP4 block scales left on the
  BF16 ``self_attn.qkv_proj`` / ``o_proj`` of every layer by the quant-config exclusion (0.79 GiB per rank).
* ``vocab_parallel_embed`` (load, ``load_gen_levers``): the token table's vocab shard per rank in MNNVL memory, read in
  place over NVLink (+2.7 GiB per rank); the drafter shares the module. A copy: bitwise the built-in embedding.
  (A non-bitwise pair check was traced to the image's DLPack typing of BF16 as float16, fixed by
  typing the segments through bytes, ``kernels/vocab_parallel_embed`` ``typed_segments``.)
* ``free_replaced_drafter_head`` (load + post-load, ``load_gen_levers``; ``mem_levers``): the DFlash drafter is built
  with its own full ``lm_head`` (3.08 GiB on Muse), which ``load_weights_from_target_model`` replaces by the target's;
  loader state keeps the replaced weight allocated into serving (a memory census: still resident at the
  KV-estimation forward, so the KV quota is 3.08 GiB smaller). Recorded at the load stage, its storage released at the
  post-load walk when no module refers to it. No arithmetic changes (bitwise); engagement line with the MiB released.
"""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Tuple

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_GEN_LEVERS"

#: Every gen lever, in install order.
LEVERS: Tuple[str, ...] = (
    "global_verify_split_kv",
    "swa_tc_decode",
    "a2a_verify_256",
    "a2a_bf16_rows",
    "drafter_arena_inplace",
    "prep_rows",
    "route_fused",
    "router_pool_overlap_512",
    "router_fused_sum",
    "router_tail",
    "router_staged",
    "sm103_expert_stack",
    "a2a_dispatch_tok",
    "a2a_dispatch_lean",
    "expert_tactic_rows",
    "cute_fc1",
    "cute_fc1_early_release",
    "bf16_expert_tactics_gen",
    "drafter_conv_fused",
    "drafter_topk_fused",
    "drafter_logit_fold",
    "drafter_topk_v2",
    "drafter_ctx_hoist",
    "drafter_window_attention",
    "verify_fold",
    "path_walk_tail",
    "store_fold",
    "free_stale_attn_scales",
    "vocab_parallel_embed",
    "softcap_fused",
    "dense_lt_algos",
    "dense_lt_rows",
    "prep_append_fold",
    "free_replaced_drafter_head",
    "step_staging",
    "gen_pad_route",
)
#: The one-hop a2a protocols' round envelope without ``a2a_verify_256`` (tokens per rank).
A2A_DEFAULT_MAX_TOKENS = 128
#: The speculative key ``global_verify_split_kv`` needs (``dispatch.speculation_of`` of DFlash, 7 drafts).
DFLASH_KEY = "dflash7"
#: Spare columns per drafter arena slot under ``drafter_arena_inplace`` (a slot relocates about once
#: per ARENA_RUNWAY / accepted-tokens-per-step verify steps; +12 % arena memory at the 2,064-column window).
ARENA_RUNWAY = 256
MIN_REQUESTS_ENV = "MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_MIN_REQUESTS"
RING_ENV = "MUSESPARK_OPEN_DEP8_VERIFY_SPLITKV_RING"
#: ``swa_tc_decode``'s most sequences per step: 22..40 (the measured batches; default 32).
SWA_TC_MAX_REQUESTS_ENV = "MUSESPARK_OPEN_DEP8_SWA_TC_MAX_REQUESTS"
SWA_TC_MAX_REQUESTS_RANGE = (22, 40)
#: Port gate of ``store_fold``: its length kernel gained the base commit's dummy-slot emptying (``ops/spec/store_fold``,
#: ``dummy_slot``) and was not yet run on a GPU in this tree. Unless this is "1" (set it once
#: ``test_store_fold_op_is_bitwise_its_reference`` and ``test_worker_fold_is_bitwise_the_builtin_eager[store]`` /
#: ``..._graph_replay_...[store]`` pass on GB300), a named ``store_fold`` is skipped with one WARNING and the folded
#: step stores through the built-in statements (``verify_fold``'s written-out store, then ``_commit_context``).
STORE_FOLD_VALIDATED_ENV = "MUSESPARK_OPEN_DEP8_STORE_FOLD_B690_VALIDATED"
#: ``bf16_expert_tactics_gen``: (fewest rows, (tile, config)) for the BF16-expert layers' decode call, as the ctx
#: lever's table (``ctx_levers.bf16_tactic_for``). Checked at EP16:
#: the DEP16 decode call (3,328 received rows, 16 local experts) at every one
#: of the 8 listed tactics is bitwise the untuned fallback ((64, 0), the served t128x64x128u2_s5 kernels) on six
#: routing loads; (128, 0) is faster on the hot ranks' local row counts and slower only on a cold rank's few rows.
#: The lockstep pace is the hot rank.
#: From 2,560 dispatched rows (16 ranks x 20 requests x 8 rows), near the measured decode call (3,328 rows = 26 requests
#: per rank, where the runner lists tiles 64 and 128). The runner lists tiles by the call's rows -- a 16-row call (KV
#: profiling) lists only tile 8 -- so a smaller call (warm-up, profiling, a light step) keeps the
#: autotuner's answer, and so does a larger call whose runner does not list (128, 0) (the gen wrapper is not strict).
GEN_BF16_EXPERT_TACTICS: Tuple[Tuple[int, Tuple[int, int]], ...] = ((2560, (128, 0)),)
#: The EP size ``GEN_BF16_EXPERT_TACTICS`` was measured at (16 local experts of 256).
GEN_BF16_EXPERT_TACTICS_MEASURED_EP: Tuple[int, ...] = (16,)
GEN_BF16_TACTIC_CHECK_ENV = "MUSESPARK_OPEN_DEP8_GEN_BF16_TACTIC_CHECK"


def _items(value) -> Tuple[str, ...]:
    return tuple(
        dict.fromkeys(part.strip().lower() for part in (value or "").split(",") if part.strip())
    )


def requested(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The gen levers ``ENV`` names, in ``LEVERS`` order.

    Raises:
        ValueError: for a name that is not a gen lever.
    """
    names = _items(environ.get(ENV))
    unknown = sorted(set(names) - set(LEVERS))
    if unknown:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {ENV}: not gen levers {unknown}; the gen levers are {list(LEVERS)}"
        )
    return tuple(name for name in LEVERS if name in names)


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Whether ``ENV`` names the gen lever ``name``."""
    if name not in LEVERS:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever {name!r} does not exist; the gen levers are {list(LEVERS)}"
        )
    return name in requested(environ)


def a2a_round_max(kernel_max: int, environ: Mapping[str, str] = os.environ) -> int:
    """The largest round (tokens per rank) a one-hop a2a protocol takes, given its kernels' ``kernel_max``:
    all of it with ``a2a_verify_256``, else at most ``A2A_DEFAULT_MAX_TOKENS``."""
    kernel_max = int(kernel_max)
    if enabled("a2a_verify_256", environ):
        return kernel_max
    return min(kernel_max, A2A_DEFAULT_MAX_TOKENS)


def _int_env(environ: Mapping[str, str], name: str) -> Optional[int]:
    raw = (environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{_dispatch.TAG} dep8 {name}={raw!r}: not an integer") from None


def verify_params(environ: Mapping[str, str] = os.environ) -> dict:
    """``{"min_requests", "ring"}`` of ``global_verify_split_kv`` (None = the kernel module's default).

    Raises:
        ValueError: a malformed value, min_requests < 2, a ring that is not a positive multiple of 4, or either set
            while ``global_verify_split_kv`` is not named.
    """
    min_requests, ring = _int_env(environ, MIN_REQUESTS_ENV), _int_env(environ, RING_ENV)
    if min_requests is not None and min_requests < 2:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {MIN_REQUESTS_ENV}={min_requests}: the kernel needs >= 2 sequences"
        )
    if ring is not None and (ring <= 0 or ring % 4):
        raise ValueError(f"{_dispatch.TAG} dep8 {RING_ENV}={ring}: a positive multiple of 4 pages")
    if (min_requests is not None or ring is not None) and not enabled(
        "global_verify_split_kv", environ
    ):
        raise ValueError(
            f"{_dispatch.TAG} dep8 {MIN_REQUESTS_ENV} / {RING_ENV} set without the gen lever "
            "global_verify_split_kv"
        )
    return {"min_requests": min_requests, "ring": ring}


def swa_tc_params(environ: Mapping[str, str] = os.environ) -> dict:
    """``{"max_requests"}`` of ``swa_tc_decode`` (None = the kernel module's default, 32).

    Raises:
        ValueError: a malformed value, one outside ``SWA_TC_MAX_REQUESTS_RANGE``, or one set while ``swa_tc_decode``
            is not named.
    """
    max_requests = _int_env(environ, SWA_TC_MAX_REQUESTS_ENV)
    lo, hi = SWA_TC_MAX_REQUESTS_RANGE
    if max_requests is not None and not lo <= max_requests <= hi:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {SWA_TC_MAX_REQUESTS_ENV}={max_requests}: {lo}..{hi} (the measured "
            "batches)"
        )
    if max_requests is not None and not enabled("swa_tc_decode", environ):
        raise ValueError(
            f"{_dispatch.TAG} dep8 {SWA_TC_MAX_REQUESTS_ENV} set without the gen lever swa_tc_decode"
        )
    return {"max_requests": max_requests}


def _ring_note() -> str:
    """For the INFO line on a device other than sm107: ``RING_ENV`` sets sm107's one-term ring only
    (``multi_request_split_kv.configure``), so name the depth this device's table gives. Empty on sm107 (and
    without a device)."""
    import torch

    from .ops.attention import multi_request_split_kv as _mr

    if not torch.cuda.is_available():
        return ""
    sm = _mr.device_sm(torch.cuda.current_device())
    if sm == 107:
        return ""
    return f" (sm107 only; sm{sm} runs its table's {_mr.RING_STAGES_BY_SM.get(sm, {}).get(1)})"


def construct_gen_levers(
    text_model: Any, model_config: Any, plan: Any, environ: Mapping[str, str] = os.environ
) -> Tuple[str, ...]:
    """The construct-time gen levers ``ENV`` names, on the adopted text model (after the plan's construct
    installers). Returns the names it installed; logs one INFO line when any is named.

    Raises:
        ValueError: for an unknown lever; ``global_verify_split_kv`` named on a deployment that is not
            DFlash with 7 drafts, or refused by its installer (agreed over the TP group).
    """
    names = requested(environ)
    params = verify_params(environ)
    swa = swa_tc_params(environ)
    row_overrides(
        environ
    )  # a malformed value or the value without its lever raises at construction
    if not names:
        return ()
    aligned_mode_notes(
        getattr(model_config, "spec_config", None),
        tuple(n for n in names if n == "drafter_arena_inplace"),
    )
    if "dense_lt_rows" in names and "dense_lt_algos" not in names:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever dense_lt_rows needs dense_lt_algos (it extends that table)"
        )
    if "cute_fc1_early_release" in names and "cute_fc1" not in names:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever cute_fc1_early_release needs cute_fc1 (it changes that "
            "lever's FC1 kernel)"
        )
    if "drafter_topk_v2" in names and "drafter_logit_fold" not in names:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_topk_v2 needs drafter_logit_fold (it replaces that "
            "fold's first launch)"
        )
    installed = []
    if "global_verify_split_kv" in names:
        spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
        if spec != DFLASH_KEY:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever global_verify_split_kv needs DFlash with 7 drafts ({DFLASH_KEY}); "
                f"this deployment's speculation is {spec!r}"
            )
        from . import layers as _layers

        if params["ring"] is not None:
            from .ops.attention import multi_request_split_kv as _mr

            _mr.configure(sm107_stages=params["ring"])
        kwargs = {} if params["min_requests"] is None else {"min_requests": params["min_requests"]}
        _layers.install_global_verify_split_kv(text_model, plan, **kwargs)
        installed.append("global_verify_split_kv")
    if "swa_tc_decode" in names:
        install_swa_tc_decode(text_model, model_config, plan, swa["max_requests"])
        installed.append("swa_tc_decode")
    if "drafter_arena_inplace" in names:
        install_drafter_arena_inplace(model_config)
        installed.append("drafter_arena_inplace")
    if "prep_rows" in names:
        install_prep_rows(text_model)
        installed.append("prep_rows")
    if "route_fused" in names:
        install_route_fused(text_model)
        installed.append("route_fused")
    if "router_pool_overlap_512" in names:
        install_router_pool_overlap_512(text_model)
        installed.append("router_pool_overlap_512")
    if "router_fused_sum" in names:
        install_router_fused_sum(text_model)
        installed.append("router_fused_sum")
    if "router_tail" in names:
        install_router_tail(text_model)
        installed.append("router_tail")
    if "router_staged" in names:
        install_router_staged(text_model)
        installed.append("router_staged")
    if "prep_append_fold" in names:
        from .kernels.prep_append_fold import layer as _fold

        _fold.install(text_model)
        installed.append("prep_append_fold")
    if "drafter_conv_fused" in names:
        install_drafter_conv_fused(model_config)
        installed.append("drafter_conv_fused")
    if "drafter_topk_fused" in names:
        install_drafter_topk_fused(model_config)
        installed.append("drafter_topk_fused")
    if "drafter_logit_fold" in names:
        install_drafter_logit_fold(model_config, topk_v2="drafter_topk_v2" in names)
        installed.append("drafter_logit_fold")
        if "drafter_topk_v2" in names:
            installed.append("drafter_topk_v2")
    if "drafter_ctx_hoist" in names:
        install_drafter_ctx_hoist(model_config)
        installed.append("drafter_ctx_hoist")
    if "softcap_fused" in names:
        install_softcap_fused(model_config)
        installed.append("softcap_fused")
    if "dense_lt_algos" in names:
        install_dense_lt_algos(rows="dense_lt_rows" in names)
        installed.append("dense_lt_algos")
        if "dense_lt_rows" in names:
            installed.append("dense_lt_rows")
    if "step_staging" in names:
        install_step_staging(text_model, model_config, environ)
        installed.append("step_staging")
    if "gen_pad_route" in names:
        install_gen_pad_route(text_model, model_config)
        installed.append("gen_pad_route")
    if "bf16_expert_tactics_gen" in names:
        install_bf16_expert_tactics_gen(text_model, model_config, environ)
        installed.append("bf16_expert_tactics_gen")
    ring_note = _ring_note() if "global_verify_split_kv" in installed else ""
    logger.info(
        f"{_dispatch.TAG} dep8 gen levers ({ENV}): named {list(names)}; installed at construction {installed} "
        f"(verify split-KV min_requests {params['min_requests'] or 'default'}, ring {params['ring'] or 'default'}"
        f"{ring_note}); "
        f"a2a round envelope {a2a_round_max(256, environ)} tokens per rank (GEN LEVER, not a fast path)"
    )
    return tuple(installed)


def install_swa_tc_decode(
    text_model: Any, model_config: Any, plan: Any, max_requests: Optional[int] = None
) -> Tuple[int, ...]:
    """``swa_tc_decode``: the sliding-window layers' verify-step decode FMHA on ``SwaTcDecodeKernel``
    (``layers.install_swa_tc_decode``; ``max_requests`` None = its default). Returns the layers' indices.

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts (8 query rows per request), or refused by the
            installer (agreed over the TP group).
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever swa_tc_decode needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from . import layers as _layers

    kwargs = {} if max_requests is None else {"max_requests": max_requests}
    return _layers.install_swa_tc_decode(text_model, plan, **kwargs)


def install_bf16_expert_tactics_gen(
    text_model: Any, model_config: Any, environ: Mapping[str, str] = os.environ
) -> Tuple[int, ...]:
    """``bf16_expert_tactics_gen``: the BF16-expert layers' FlashInfer MoE calls at ``GEN_BF16_EXPERT_TACTICS`` (the
    ctx lever's scoped wrapper and installer with the gen table). Returns the layer indices; the refusal (another GPU,
    another EP size, no BF16-expert layer, another leaf) is agreed over the TP group.

    Raises:
        ValueError: as ``ctx_levers.install_bf16_expert_tactics``; or a malformed check count.
    """
    from . import ctx_levers as _ctx

    raw = (environ.get(GEN_BF16_TACTIC_CHECK_ENV) or "0").strip()
    try:
        check = int(raw)
    except ValueError:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {GEN_BF16_TACTIC_CHECK_ENV}={raw!r}: not an integer"
        ) from None
    indices = _ctx.install_bf16_expert_tactics(
        text_model,
        getattr(model_config, "quant_config", None),
        table=GEN_BF16_EXPERT_TACTICS,
        measured_ep=GEN_BF16_EXPERT_TACTICS_MEASURED_EP,
        label="gen lever bf16_expert_tactics_gen",
        check=check,
        strict=False,
    )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever bf16_expert_tactics_gen: BF16-expert layers "
        f"{list(indices)} name the FlashInfer "
        f"BF16 MoE tactic {dict((low, list(t)) for low, t in GEN_BF16_EXPERT_TACTICS)} (from that "
        f"many rows) instead of "
        f"the untuned fallback (GEN LEVER, bitwise; a call whose runner does not list it keeps the fallback)"
        + (f"; bitwise check of the first {check} eager calls per layer" if check > 0 else "")
    )
    return indices


class RealRowsWriter:
    """``gen_pad_route``'s ``runtime_hooks.ForwardRowsWriter``: the device word every v2 dispatch reads (the rank's
    real rows of the step) and its per-step write."""

    #: The word's value when every row must route (a context step, or before the first forward).
    ALL_ROWS = 1 << 30

    def __init__(self, per_request: int, device: Any = None) -> None:
        import torch

        self.per_request = int(per_request)
        self.rows = torch.full(
            (1,), self.ALL_ROWS, dtype=torch.int32, device=device if device is not None else "cuda"
        )
        self._last: Optional[int] = None
        self.steps = 0
        #: Per-step host observers (``observer(step)``, after the word is written), e.g. ``prep_append_fold``'s
        #: padding-page guard poll: the list on the model (``text_model._d8_step_observers``) at install.
        self.observers: list = []

    def real_rows(self, scheduled_requests: Any) -> int:
        """An upper bound of the step's real rows, which are a prefix of its rows (the engine appends its CUDA-graph
        padding after them): ``per_request`` per real generation request; any context request -> ``ALL_ROWS``."""
        if any(not r.is_attention_dp_dummy for r in scheduled_requests.context_requests):
            return self.ALL_ROWS
        gen = sum(
            1
            for r in scheduled_requests.generation_requests
            if not r.is_attention_dp_dummy and not getattr(r, "is_cuda_graph_dummy", False)
        )
        return self.per_request * gen

    def before_forward(self, scheduled_requests: Any) -> None:
        rows = self.real_rows(scheduled_requests)
        if (
            rows != self._last
        ):  # in stream order before this forward; an unchanged word needs no write
            self.rows.fill_(rows)
            self._last = rows
        if self.steps == 0:
            logger.info(
                f"{_dispatch.TAG} dep8 gen lever gen_pad_route: first forward, real rows {rows} "
                f"({self.per_request} per generation request)"
            )
        self.steps += 1
        for observer in self.observers:
            observer(self.steps)


def install_step_staging(
    text_model: Any, model_config: Any, environ: Mapping[str, str] = os.environ
) -> None:
    """``step_staging``: the attention-DP step input staging and the sampler store writer as the shell's executor
    hooks (``kernels/step_staging.install``: ``text_model._d8_runtime_extra``). Rank-local, idempotent.

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts (the audited prepare is DFlash's).
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever step_staging needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from .kernels import step_staging as _staging

    _staging.install(text_model, model_config, environ)


def install_gen_pad_route(text_model: Any, model_config: Any) -> int:
    """``gen_pad_route``: the real-row word on every v2 dispatch of this process and its writer on the model
    (``text_model._d8_forward_rows``, exposed as ``RuntimeHooks.forward_rows``). Returns the rows per request.

    Raises:
        ValueError: the deployment is not attention DP (no attention-DP padding to skip).
    """
    mapping = getattr(model_config, "mapping", None)
    if mapping is None or not getattr(mapping, "enable_attention_dp", False):
        raise ValueError(f"{_dispatch.TAG} dep8 gen lever gen_pad_route needs attention DP")
    spec = getattr(model_config, "spec_config", None)
    per_request = 1 + int(getattr(spec, "max_draft_len", 0) or 0) if spec is not None else 1
    writer = RealRowsWriter(per_request)
    writer.observers = getattr(text_model, "_d8_step_observers", [])
    from .kernels import a2a_decode as _a2a_decode

    _a2a_decode.set_real_rows(writer.rows)
    text_model._d8_forward_rows = writer
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever gen_pad_route: v2 dispatches route only each step's real rows "
        f"({per_request} per generation request; CUDA-graph padding rows reach no expert) (GEN LEVER, not a fast path)"
    )
    return per_request


#: Gen levers built on the dense (VANILLA) drafter arena: inert under a paged (TRTLLM / FA4) drafter
#: (``drafter_window_attention`` refuses one at load).
DENSE_ARENA_LEVERS = ("drafter_arena_inplace", "verify_fold", "store_fold")
#: Gen levers that engage only where the built-in step is greedy / exact-match (no rejection sampling).
GREEDY_ONLY_LEVERS = ("verify_fold", "store_fold", "path_walk_tail")


def aligned_mode_notes(spec_config: Any, names: Tuple[str, ...]) -> Tuple[str, ...]:
    """Log-only: the named levers that stay inert in the aligned speculative mode of this ``spec_config`` (a non-VANILLA
    drafter attention backend: the paged draft KV has no dense arena; ``use_rejection_sampling``: sampled batches take
    the built-in rejection sampler, ``_sample_dflash2_block``). Returns them; one WARNING when any.
    Changes nothing."""
    backend = str(getattr(spec_config, "attention_backend", "VANILLA") or "VANILLA").upper()
    rejection = bool(getattr(spec_config, "use_rejection_sampling", False))
    inert = []
    for name in names:
        if (backend != "VANILLA" and name in DENSE_ARENA_LEVERS) or (
            rejection and name in GREEDY_ONLY_LEVERS
        ):
            inert.append(name)
    if inert:
        logger.warning(
            f"{_dispatch.TAG} dep8 gen levers {','.join(inert)} named with drafter attention_backend {backend} and "
            f"use_rejection_sampling {rejection}: they engage only on the dense VANILLA drafter arena and / or "
            "greedy batches, and stay inert on the steps they do not take (the built-in step runs there)"
        )
    return tuple(inert)


def install_drafter_arena_inplace(model_config: Any) -> None:
    """``drafter_arena_inplace``: hand ``speculative/dflash.py`` the in-place windowed arena with this
    target's relocation op (process-wide; read when the drafter arena is allocated, at the first
    forward).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_arena_inplace needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from tensorrt_llm._torch.speculative import dflash as _dflash

    from .ops.spec.arena_relocate import arena_relocate

    _dflash.set_window_arena_inplace(
        arena_relocate, ARENA_RUNWAY, source=f"{_dispatch.TAG} dep8 gen lever drafter_arena_inplace"
    )


#: The package of the sm103 TEP target (``router_fused_sum`` calls its ``ops/moe/router_gemm`` unchanged).
TEP_PACKAGE = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep"
)


def install_router_fused_sum(text_model: Any) -> int:
    """``router_fused_sum``: the large router op of every flat MoE layer becomes the TEP ``router_gemm`` at its rows
    (9..512), the served large op elsewhere (idempotent). Returns how many layers.

    Raises:
        ValueError: when no flat MoE layer carries the ``router_bf16x3`` ops (the lever would do nothing).
    """
    import importlib

    tep = importlib.import_module(TEP_PACKAGE + ".ops.moe.router_gemm")
    count = 0
    for layer in getattr(text_model, "layers", ()):
        moe = getattr(layer, "feed_forward", None)
        ops = getattr(moe, "_d8_router_ops", None)
        if ops is None:
            continue
        small, large = ops
        if not getattr(large, "_d8_fused_sum", False):
            served = large

            def fused(hidden_states, weight, scale, _served=served):
                if tep.MIN_ROWS <= hidden_states.shape[0] <= tep.MAX_ROWS:
                    return tep.router_gemm(hidden_states, weight, scale)
                return _served(hidden_states, weight, scale)

            fused._d8_fused_sum = True
            moe._d8_router_ops = (small, fused)
        count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever router_fused_sum: no flat MoE layer runs router_bf16x3"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever router_fused_sum: {count} MoE routers run the TEP router_gemm (BF16x3 GEMM, "
        f"split-K sum + scale in one PDL kernel) at {tep.MIN_ROWS}..{tep.MAX_ROWS} rows above the small band "
        "(GEN LEVER, budgeted: not bitwise router_bf16x3_large)"
    )
    return count


def install_router_tail(text_model: Any) -> int:
    """``router_tail``: every flat MoE layer's router band runs ``ops.moe.router_tail.router_route``
    (``Dep8MoE._d8_route``). Returns how many layers (idempotent).

    Raises:
        ValueError: a flat MoE layer whose large router op is not ``router_fused_sum``'s, whose routing method does not
            run the Torch-order fused routing (``route_fused``), or whose routing scales are not BF16; no flat MoE
            layer.
    """
    import torch

    from .ops.moe import router_tail as _tail

    count = 0
    for index, layer in enumerate(getattr(text_model, "layers", ())):
        moe = getattr(layer, "feed_forward", None)
        ops = getattr(moe, "_d8_router_ops", None)
        if ops is None:
            continue
        if not getattr(ops[1], "_d8_fused_sum", False):
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever router_tail: layer {index}'s router is not "
                "router_fused_sum's TEP router_gemm (name router_fused_sum)"
            )
        experts = moe.experts
        routing = experts.routing_method
        if not (
            getattr(routing, "_full_routing_all_batches", False)
            and getattr(routing, "_full_routing_torch_order", False)
        ):
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever router_tail: layer {index}'s routing "
                f"above 128 rows is not "
                "the Torch-order fused kernel (name route_fused)"
            )
        dtype = experts.backend.input_requirement.routing_scales_dtype
        if dtype != torch.bfloat16:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever router_tail: layer {index}'s routing scales are {dtype}, "
                "the tail stores BF16"
            )
        moe._d8_router_tail = _tail
        count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever router_tail: no flat MoE layer runs router_bf16x3"
        )
    if _tail.CUDA:
        lib = _tail.cuda_library()
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever router_tail: the Torch-order tail at "
            f"{_tail.CUDA_SPLITS[0]}..{_tail.CUDA_SPLITS[1]} "
            f"K splits runs the CUDA tail ({_tail.CUDA_ENV}=1; registers, local bytes, shared bytes, CTAs per SM, "
            f"candidates: {lib.kernel_info()})"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever router_tail: {count} MoE layers run the router GEMM + one tail kernel "
        f"(split-K sum x scale, top-8, BF16 scales) above the small band up to {_tail.MAX_ROWS} rows "
        "(GEN LEVER, bitwise the served three-kernel tail)"
    )
    return count


def install_router_staged(text_model: Any) -> int:
    """``router_staged``: every flat MoE layer that runs ``router_tail`` takes the staged router GEMM in its band
    (``Dep8MoE._d8_router_staged``). Returns how many layers (idempotent).

    Raises:
        ValueError: a flat MoE layer without ``router_tail``; no flat MoE layer.
    """
    from .ops.moe import router_tail as _tail

    count = 0
    for index, layer in enumerate(getattr(text_model, "layers", ())):
        moe = getattr(layer, "feed_forward", None)
        if getattr(moe, "_d8_router_ops", None) is None:
            continue
        if getattr(moe, "_d8_router_tail", None) is None:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever router_staged: layer {index} does not run router_tail "
                "(name router_tail)"
            )
        moe._d8_router_staged = True
        count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever router_staged: no flat MoE layer runs router_bf16x3"
        )
    epi_mode, prologue = _tail.STAGED_BUILD
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever router_staged: {count} MoE layers run the staged router GEMM (build "
        f"{epi_mode}{' + weight prologue' if prologue else ''}) at "
        f"{_tail.STAGED_MIN_ROWS}..{_tail.STAGED_MAX_ROWS} rows "
        "(GEN LEVER, bitwise the served GEMM)"
    )
    return count


def install_prep_rows(text_model: Any) -> int:
    """``prep_rows``: set the catalog ``preattn_prep`` kernel switch on every attention module that runs
    the op (``Dep8Attention._d8_prep``). Returns how many.

    Raises:
        ValueError: when no attention module of the model runs the op (the lever would do nothing).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        VERIFY_ROW_KERNEL_MIN_ROWS,
    )

    count = 0
    for layer in getattr(text_model, "layers", ()):
        attention = getattr(layer, "self_attn", None)
        if getattr(attention, "_d8_prep", None) is not None:
            attention._d8_prep_min_rows = VERIFY_ROW_KERNEL_MIN_ROWS
            count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever prep_rows: no attention module runs preattn_prep "
            "(the composition has no prep fast path)"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever prep_rows: {count} attention modules run preattn_prep's 16-row "
        f"kernel from {VERIFY_ROW_KERNEL_MIN_ROWS + 1} rows (GEN LEVER, bitwise the per-row kernel)"
    )
    return count


def install_router_pool_overlap_512(text_model: Any) -> int:
    """``router_pool_overlap_512``: every flat MoE layer that runs ``router_pool_overlap`` (its side stream set)
    overlaps up to ``moe.OVERLAP_LARGE_MAX_ROWS`` local rows. Returns how many.

    Raises:
        ValueError: when no MoE layer runs ``router_pool_overlap`` (the lever would do nothing).
    """
    from .moe import OVERLAP_LARGE_MAX_ROWS, Dep8MoE

    count = 0
    for layer in getattr(text_model, "layers", ()):
        moe = getattr(layer, "feed_forward", None)
        if isinstance(moe, Dep8MoE) and moe._d8_overlap is not None:
            moe._d8_overlap_max_rows = OVERLAP_LARGE_MAX_ROWS
            count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever router_pool_overlap_512: no MoE layer runs router_pool_overlap "
            "(the composition has no overlap fast path)"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever router_pool_overlap_512: {count} MoE layers overlap the router with the "
        f"pool at 1..{OVERLAP_LARGE_MAX_ROWS} local rows (GEN LEVER, placement only, bitwise)"
    )
    return count


def row_overrides(environ: Mapping[str, str] = os.environ) -> tuple:
    """The spans of ``expert_tactic_rows`` (``table.ROW_OVERRIDES_ENV``); () when the lever is not named.

    Raises:
        ValueError: a malformed value, the lever named without spans, or spans without the lever.
    """
    from .kernels.expert_tactics.table import ROW_OVERRIDES_ENV, parse_row_overrides

    spans = parse_row_overrides(environ.get(ROW_OVERRIDES_ENV, ""))
    named = "expert_tactic_rows" in requested(environ)
    if named and not spans:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows needs {ROW_OVERRIDES_ENV}"
        )
    if spans and not named:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {ROW_OVERRIDES_ENV} set without the gen lever expert_tactic_rows"
        )
    return spans


def install_expert_tactic_rows(shell: Any, environ: Mapping[str, str] = os.environ) -> int:
    """``expert_tactic_rows``: every flat MoE layer's expert tactics take the named row spans (idempotent).
    Collective over the TP group (the check runs on every rank, the refusal agreed). Returns how many layers.

    Raises:
        ValueError: no layer has expert tactics installed, or a span the served call cannot take
            (``table.check_row_overrides``).
    """
    import dataclasses

    from .kernels.a2a_stack import transport as _transport
    from .kernels.expert_tactics.table import check_row_overrides
    from .kernels.flat_moe import expert_arguments
    from .moe import Dep8MoE

    spans = row_overrides(environ)
    moes = [
        layer.feed_forward
        for layer in shell.llm.model.layers
        if isinstance(layer.feed_forward, Dep8MoE)
    ]
    moes = [moe for moe in moes if moe._d8_tactics is not None]
    if moes and all(moe._d8_tactics.overrides == spans for moe in moes):
        return len(moes)

    def install():
        if not moes:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows: no layer has expert tactics"
            )
        checked: dict = {}
        refusals = []
        for moe in moes:
            arguments = expert_arguments(moe.experts.backend)
            geometry = (moe.expert_hidden_size, moe.top_k) + tuple(
                (name, int(value))
                for name, value in sorted(arguments.items())
                if isinstance(value, (bool, int))
            )
            if geometry not in checked:
                checked[geometry] = check_row_overrides(
                    arguments, moe.expert_hidden_size, moe.top_k, spans, tuple(_transport.TILES)
                )
            refusals.extend(checked[geometry])
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows cannot "
                f"serve: " + "; ".join(sorted(set(refusals)))
            )
        for moe in moes:
            moe._d8_tactics = dataclasses.replace(moe._d8_tactics, overrides=spans)
        return len(moes)

    count = _dispatch.agreed_install(_weights_mapping(shell), install)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever expert_tactic_rows: {count} flat MoE layers take "
        + ", ".join(f"rows {a}-{b} -> {list(t)}" for a, b, t in spans)
        + " (GEN LEVER; lossless only where the lab bench measured the pair bitwise the bucket's tactic)"
    )
    return count


def install_cute_fc1_early_release() -> bool:
    """``cute_fc1_early_release``: the CuTe FC1 kernel class frees its overlapping accumulator after the overlapped
    subtile (``early_acc_release``); the FC1 runner's compiled kernels are dropped so the next call compiles with it.
    Process-wide and bitwise (only when the accumulator is released moves). Returns whether this call set it.
    """
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _ops
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (  # noqa: E501
        BlockScaledContiguousGatherGroupedGemmKernel as _Kernel,
    )

    if _Kernel.early_acc_release:
        return False
    _Kernel.early_acc_release = True
    _ops.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner.kernel_cache.clear()
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever cute_fc1_early_release: the CuTe FC1 epilogue frees its overlapping "
        "accumulator after the overlapped subtile (bitwise; the next tile's MMA starts sooner)"
    )
    return True


def install_cute_fc1(shell: Any) -> bool:
    """``cute_fc1``: every a2a_stack protocol's tile-128 rounds run FC1 on the CuTe DSL gather grouped GEMM
    and FC2 on TRTLLM-Gen (``kernels/a2a_stack/cute_fc1``). Load stage, after ``sm103_expert_stack`` (and
    ``expert_tactic_rows``, whose buffers it grows on top of). Returns whether this call installed it (False: already
    there). Collective over the TP group (refusal agreed).

    Raises:
        ValueError: no a2a_stack protocol, a layer refuses, or the device is not sm103.
    """
    from .comm import moe_comms
    from .kernels.a2a_stack import StackProtocol
    from .kernels.a2a_stack import cute_fc1 as _cute_fc1
    from .moe import Dep8MoE

    text_model = shell.llm.model
    layers = []
    for (index, comm), layer in zip(moe_comms(text_model), text_model.layers):
        moe = getattr(layer, "feed_forward", None)
        protos = [p for p in getattr(comm, "_d8_protocols", ()) if isinstance(p, StackProtocol)]
        if isinstance(moe, Dep8MoE) and protos:
            layers.append((index, moe, comm, protos[0]))
    if layers and all(getattr(p, "cute_fc1", None) is not None for _, _, _, p in layers):
        return False
    ep = layers[0][2].ep_size if layers else 0
    grown: list = []

    def install():
        grown.extend(_cute_fc1.install(layers, ep, logger.info))
        return len(layers)

    count = _dispatch.agreed_install(_weights_mapping(shell), install)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever cute_fc1: {count} a2a_stack layers run FC1 on the CuTe "
        f"DSL gather grouped GEMM "
        f"(tile 128, MMA (128, 256), cluster (1, 1), index = the dispatch's p2t) and FC2 on TRTLLM-Gen for rounds at "
        f"tile 128 and >= {os.environ.get(_cute_fc1.MIN_ROWS_ENV, '0') or '0'} dispatched rows"
        + (f"; buffers grown: {', '.join(grown)}" if grown else "; buffers already large enough")
        + (
            f"; bitwise check of the first {os.environ.get(_cute_fc1.CHECK_ENV)} eager rounds"
            if os.environ.get(_cute_fc1.CHECK_ENV, "0").strip() not in ("", "0")
            else ""
        )
    )
    return True


def install_sm103_expert_stack(shell: Any) -> bool:
    """``sm103_expert_stack``: ``expert_tactics`` + ``a2a_stack`` on the gen role of a GB300 deployment (module
    docstring). Returns whether the stack protocol was newly installed (False: already there). Collective over the
    TP group (both installers agree their refusals).

    Raises:
        ValueError: on a device other than sm103, without the plan's ``a2a_decode``, or when either installer refuses.
    """
    from tensorrt_llm.logger import logger

    from . import weights as _weights
    from .comm import moe_comms
    from .kernels.a2a_stack import StackProtocol
    from .kernels.expert_tactics.table import device_sm

    sm = device_sm()
    if sm != 103:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever sm103_expert_stack is the sm103 form of expert_tactics + "
            f"a2a_stack; on sm{sm} the composition serves them (do not name the lever)"
        )
    plan = getattr(shell, "_plan", None)
    if plan is None or "a2a_decode" not in plan.paths:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever sm103_expert_stack needs the plan's a2a_decode"
        )
    comms = [comm for _, comm in moe_comms(shell.llm.model) if comm is not None]
    before = any(
        isinstance(p, StackProtocol) for comm in comms for p in getattr(comm, "_d8_protocols", ())
    )
    _weights.install_expert_tactics(shell, plan)
    _weights.install_a2a_stack(shell, plan)
    if before:
        return False
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever sm103_expert_stack: expert_tactics (sm103 table) "
        f"+ a2a_stack installed "
        f"on the gen role ({len(comms)} MoE communication objects)"
    )
    return True


def install_a2a_dispatch_tok(shell: Any) -> bool:
    """``a2a_dispatch_tok``: every a2a_stack protocol of the model's MoE communication objects dispatches on the token
    grid (``StackProtocol.token_grid``; module docstring). Returns whether this call switched any (False: already on).
    Collective over the TP group (refusal agreed).

    Raises:
        ValueError: no MoE communication object carries the a2a_stack protocol (name ``sm103_expert_stack`` first).
    """
    from tensorrt_llm.logger import logger

    from .comm import moe_comms
    from .kernels.a2a_stack import StackProtocol

    comms = [comm for _, comm in moe_comms(shell.llm.model) if comm is not None]
    stacks = [
        p
        for comm in comms
        for p in getattr(comm, "_d8_protocols", ())
        if isinstance(p, StackProtocol)
    ]

    def install():
        if not stacks:
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever a2a_dispatch_tok needs the a2a_stack protocol "
                f"(sm103_expert_stack, installed before it)"
            )
        changed = sum(1 for p in stacks if not p.token_grid)
        for p in stacks:
            p.token_grid = True
        return changed

    changed = _dispatch.agreed_install(_weights_mapping(shell), install)
    if changed:
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever a2a_dispatch_tok: {len(stacks)} a2a_stack "
            f"protocols dispatch on the "
            f"token grid (lxm_dispatch_tok_kernel; same writes as the rmax x ep grid)"
        )
    return changed > 0


def install_a2a_dispatch_lean(shell: Any) -> bool:
    """``a2a_dispatch_lean``: every a2a_stack protocol of the model's MoE communication objects dispatches with the
    token-grid kernel's LEAN instantiation (``StackProtocol.lean``; module docstring). Returns whether this call
    switched any (False: already on). Collective over the TP group (refusal agreed).

    Raises:
        ValueError: no a2a_stack protocol, or one not on the token grid (name ``a2a_dispatch_tok`` first).
    """
    from tensorrt_llm.logger import logger

    from .comm import moe_comms
    from .kernels.a2a_stack import LEAN_RX_BATCH, StackProtocol

    comms = [comm for _, comm in moe_comms(shell.llm.model) if comm is not None]
    stacks = [
        p
        for comm in comms
        for p in getattr(comm, "_d8_protocols", ())
        if isinstance(p, StackProtocol)
    ]

    def install():
        if not stacks or not all(p.token_grid for p in stacks):
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever a2a_dispatch_lean needs every a2a_stack protocol on the "
                f"token grid (sm103_expert_stack and a2a_dispatch_tok, installed before it)"
            )
        changed = sum(1 for p in stacks if not p.lean)
        for p in stacks:
            p.lean = True
        return changed

    changed = _dispatch.agreed_install(_weights_mapping(shell), install)
    if changed:
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever a2a_dispatch_lean: {len(stacks)} a2a_stack "
            f"protocols dispatch with "
            f"the lean token-grid kernel (receive groups of {LEAN_RX_BATCH} sources; same writes and values)"
        )
    return changed > 0


def _weights_mapping(shell: Any):
    from .weights import _mapping

    return _mapping(shell)


def install_route_fused(text_model: Any) -> int:
    """``route_fused``: turn on the image routing method's fused Torch-order path above 128 rows on every
    MoE layer (``feed_forward.experts.routing_method``). Returns how many.

    Raises:
        ValueError: when a MoE layer's routing method lacks the built-in switches, or no layer has one.
    """
    count = 0
    for index, layer in enumerate(getattr(text_model, "layers", ())):
        experts = getattr(getattr(layer, "feed_forward", None), "experts", None)
        routing = getattr(experts, "routing_method", None)
        if routing is None:
            continue
        if not (
            hasattr(routing, "_full_routing_all_batches")
            and hasattr(routing, "_full_routing_torch_order")
        ):
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever route_fused: layer {index}'s routing method "
                f"{type(routing).__name__} has no fused large-batch switches"
            )
        routing._full_routing_all_batches = True
        routing._full_routing_torch_order = True
        count += 1
    if not count:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever route_fused: the model has no MoE routing method"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever route_fused: {count} MoE routing methods route steps above 128 rows "
        "with the fused Torch-order kernel (GEN LEVER, bitwise the torch.topk path)"
    )
    return count


def install_drafter_conv_fused(model_config: Any) -> None:
    """``drafter_conv_fused``: route the image drafter's ``dflash2_grouped_conv`` through this target's
    ``dflash2_block_conv`` for every call it takes (process-wide, idempotent).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_conv_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from tensorrt_llm._torch.models import modeling_dflash as _md

    from .ops.spec.dflash2_block_conv import dflash2_block_conv

    original = getattr(_md.dflash2_grouped_conv, "_d8_original", _md.dflash2_grouped_conv)

    def fused(hidden_states, delta, base_kernel, block_size, group_size):
        try:
            dflash2_block_conv.is_valid(hidden_states, delta, base_kernel, block_size, group_size)
        except AssertionError:
            return original(hidden_states, delta, base_kernel, block_size, group_size)
        return dflash2_block_conv(hidden_states, delta, base_kernel, block_size, group_size)

    fused._d8_original = original
    _md.dflash2_grouped_conv = fused
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_conv_fused: the drafter's dflash2_grouped_conv runs the "
        "dflash2_block_conv Triton launch (GEN LEVER, bitwise the torch chain)"
    )


def install_drafter_topk_fused(model_config: Any) -> None:
    """``drafter_topk_fused``: hand ``speculative/dflash.py`` this target's exact full-vocabulary top-k.

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    import torch

    from tensorrt_llm._torch.speculative import dflash as _dflash

    from .ops.spec.vocab_topk import vocab_topk

    def topk(logits, k):
        try:
            vocab_topk.is_valid(logits, k)
        except ValueError:
            return torch.topk(logits, k, dim=-1)
        return vocab_topk(logits, k)

    _dflash.set_draft_topk(topk, source=f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused")
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_topk_fused: the DFlash 2 selector's full-vocabulary top-16 runs "
        "vocab_topk (GEN LEVER, bitwise torch.topk)"
    )


def install_drafter_logit_fold(model_config: Any, topk_v2: bool = False) -> None:
    """``drafter_logit_fold``: hand ``speculative/dflash.py`` the fold of the drafter's logit transform into the
    full-vocabulary top-16 (``vocab_topk_fold``). The table is built per drafter (and its multiplier / softcap) at
    the first EAGER step that takes the fold, logged once; under a CUDA-graph capture with no table yet the fold
    declines (one WARNING; that graph records the built-in path), so no graph ever reads a table another graph's
    replay fills. A call the op does not take returns None (the built-in runs).

    ``topk_v2`` (gen lever ``drafter_topk_v2``): beside the table, on the same eager step, ``tie_lo`` of it (checked
    over all 65,536 keys; a failure keeps the fold, one WARNING); then calls of at least ``MIN_ROWS`` rows with an even
    vocabulary run ``vocab_topk_fold_v2`` (the same bits), the others the fold. One INFO line per distinct row count.

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    import torch

    from tensorrt_llm._torch.speculative import dflash as _dflash

    from .ops.spec.vocab_topk import transform_table, vocab_topk_fold
    from .ops.spec.vocab_topk_v2 import MIN_ROWS, tie_lo, vocab_topk_fold_v2

    tables = {}
    los = {}
    warned = []
    paths = set()
    declines = set()

    def declined(reason: str):
        # One INFO line per distinct reason (host only): which condition kept the fold out (a served gen
        # trace once ran the built-in transform + v1 top-k in every graph and no line said why).
        if reason not in declines:
            declines.add(reason)
            logger.info(
                f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold declined a call: {reason}; the built-in "
                "transform and top-k run"
            )
        return None

    def build(draft_model, device, multiplier, softcap, key) -> None:
        """The transform table (and v2's ``lo``) of ``key``: eager only (never inside a capture)."""
        try:
            tables[key] = transform_table(draft_model.apply_draft_logit_transform, device)
        except ValueError as exc:  # a transform that is not FP32-valued: never folded
            tables[key] = None
            logger.warning(f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold declined: {exc}")
            return
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold: transform table built for multiplier "
            f"{multiplier!r} softcap {softcap!r} on {device} (eager)"
        )
        if topk_v2:
            try:
                lo = tie_lo(tables[key])
            except (
                ValueError
            ) as exc:  # the transform's tie groups are not R intervals: the fold stays
                los[key] = None
                logger.warning(
                    f"{_dispatch.TAG} dep8 gen lever drafter_topk_v2 declined: {exc}; the fold runs"
                )
            else:
                assert lo.is_cuda and not lo.is_meta, (
                    "drafter_topk_v2: lo must be a materialized CUDA tensor"
                )
                los[key] = lo
                logger.info(
                    f"{_dispatch.TAG} dep8 gen lever drafter_topk_v2: tie groups of the transform checked over "
                    f"65,536 keys (eager); v2 first launch from {MIN_ROWS} rows"
                )

    def prebuild(draft_model, device) -> bool:
        """Build ``draft_model``'s table now (the post-load walk, before the KV estimation, the warm-up and every
        CUDA-graph capture), so that no capture can be the first call and record the built-in path. True when this
        call built it."""
        multiplier = getattr(draft_model, "logit_multiplier", 1.0)
        softcap = getattr(draft_model, "logit_softcap", None)
        if multiplier == 1.0 and softcap is None:
            return False
        device = torch.device(device)
        key = (
            id(draft_model),
            multiplier,
            softcap,
            device,
        )  # fold's key: logits.device is an indexed device
        if key in tables or torch.cuda.is_current_stream_capturing():
            return False
        build(draft_model, device, multiplier, softcap, key)
        return True

    def fold(logits, k, draft_model):
        multiplier = getattr(draft_model, "logit_multiplier", 1.0)
        softcap = getattr(draft_model, "logit_softcap", None)
        if multiplier == 1.0 and softcap is None:
            return None  # no transform: the built-in top-k ranks the BF16 logits themselves
        entry = (
            "called",
            tuple(logits.shape),
            str(logits.dtype),
            bool(torch.cuda.is_current_stream_capturing()),
        )
        if entry not in declines:
            declines.add(entry)
            logger.info(
                f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold called: logits {entry[1]} {entry[2]}, "
                f"k {k}, capturing {entry[3]}"
            )
        key = (id(draft_model), multiplier, softcap, logits.device)
        if key not in tables:
            if torch.cuda.is_current_stream_capturing():
                # Never under a capture: the table's kernels would be recorded into that graph and the tensor would hold
                # values only after it replayed, while every later graph would read it. This graph captures the
                # built-in transform + top-k; an eager step (the engine's warm-up runs one first) builds the table.
                if not warned:
                    warned.append(key)
                    logger.warning(
                        f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold declined inside a CUDA-graph capture: no "
                        "transform table yet (built only on an eager step); this graph runs the built-in transform"
                    )
                return None
            build(draft_model, logits.device, multiplier, softcap, key)
        table = tables[key]
        if table is None:
            return declined("the drafter's transform is not FP32-valued (no table)")
        try:
            vocab_topk_fold.is_valid(logits, k, table)
        except ValueError as exc:
            return declined(
                f"{exc} (logits {tuple(logits.shape)} {logits.dtype}, contiguous "
                f"{logits.is_contiguous()}, k {k})"
            )
        lo = los.get(key)
        if lo is not None:
            rows = logits.numel() // logits.shape[-1]
            v2 = (
                rows >= MIN_ROWS and logits.shape[-1] % 2 == 0 and logits.data_ptr() % 4 == 0
            )  # BF16 pairs
            if (rows, v2) not in paths:
                paths.add((rows, v2))
                target = (
                    "vocab_topk_fold_v2"
                    if v2
                    else f"vocab_topk_fold (below {MIN_ROWS} rows / odd / unaligned)"
                )
                logger.info(
                    f"{_dispatch.TAG} dep8 gen lever drafter_topk_v2: {rows} rows x {logits.shape[-1]} -> {target}"
                )
            if v2:
                return vocab_topk_fold_v2(logits, k, table, lo)
        return vocab_topk_fold(logits, k, table)

    fold.prebuild = prebuild
    global _LOGIT_FOLD
    _LOGIT_FOLD = fold
    _dflash.set_draft_logit_fold(fold, source=f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold")
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_logit_fold: the drafter's logit transform is folded into the "
        "full-vocabulary top-16 (vocab_topk_fold, GEN LEVER, bitwise torch.topk of the transformed logits)"
    )


#: The installed ``drafter_logit_fold`` (its ``prebuild(draft_model, device)`` is called at the post-load walk).
_LOGIT_FOLD = None


def prebuild_drafter_logit_fold(shell: Any) -> bool:
    """``drafter_logit_fold`` (post-load): build the loaded drafter's transform table (and ``drafter_topk_v2``'s tie
    bounds) eagerly, before the KV-cache estimation, the warm-up and every CUDA-graph capture.

    In a served gen trace (16 steps, every one a graph replay) the drafter's head output went
    straight (BF16, no FP32 cast: ``_logit_fold_ready`` held, the drafter's processor is the stock
    ``LogitsProcessor`` that ``SpecDecOneEngineForCausalLM`` hands it before ``MuseSparkOpenForCausalLM`` replaces the
    target's) into ``_soft_cap_kernel`` [189 x 50] and the v1 ``_vocab_topk_chunk_kernel``: the fold was chosen and
    returned None in every captured graph, i.e. no table existed when the graphs were captured (the in-capture
    decline), whatever eager step was meant to build it first. Building it here removes that order dependence; the
    fold itself (and its bits) is unchanged. Rank-local, idempotent. Returns True when this call built the table."""
    fold = _LOGIT_FOLD
    if fold is None:
        return False
    import torch

    lm = getattr(shell, "llm", shell)
    draft = getattr(lm, "draft_model", None)
    if draft is None or not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    return bool(fold.prebuild(draft, device))


def install_drafter_ctx_hoist(model_config: Any) -> None:
    """``drafter_ctx_hoist``: turn on ``speculative/dflash.py``'s drafter context hoist (see the lever list).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_ctx_hoist needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    from tensorrt_llm._torch.speculative import dflash as _dflash

    _dflash.set_draft_ctx_hoist(f"{_dispatch.TAG} dep8 gen lever drafter_ctx_hoist")
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_ctx_hoist: the drafter's context projection of the verify rows runs "
        "on a side stream under the sampling and acceptance (GEN LEVER, bitwise: same calls, same inputs)"
    )


def construct_mem_levers(
    text_model: Any, model_config: Any, environ: Mapping[str, str] = os.environ
) -> Tuple[str, ...]:
    """The construct-time memory levers ``ENV`` names (``mem_levers``), on the adopted text model; the names it
    applied. Also refuses, at construction, a load-time memory lever the deployment cannot take.

    """
    names = requested(environ)
    done = []
    if "free_stale_attn_scales" in names:
        from . import mem_levers as _mem

        freed = _mem.free_stale_attn_scales(text_model)
        done.append("free_stale_attn_scales")
        logger.info(
            f"{_dispatch.TAG} dep8 gen lever free_stale_attn_scales: unregistered the stale uint8 weight_scale of "
            f"{freed['modules']} unquantized Linear modules ({freed['bytes'] / 2**30:.3f} GiB on device now; "
            "0 if not yet materialized) (GEN LEVER, not a fast path)"
        )
    return tuple(done)


def load_gen_levers(
    shell: Any, environ: Mapping[str, str] = os.environ, stage: str = "load"
) -> Tuple[str, ...]:
    """The load-time memory levers ``ENV`` names (``mem_levers``), after the plan's load-hook fast paths; the names
    installed now (an already installed lever is skipped: idempotent). ``stage`` "load" (the target's ``load_weights``)
    or "post" (the post-load walk, after the drafter's weights). Collective over the TP group when a load-time lever is
    named: every rank calls this at the same point."""
    if stage not in ("load", "post"):
        raise ValueError(f"{_dispatch.TAG} dep8 load_gen_levers: stage {stage!r}")
    names = requested(environ)
    done = []
    if "drafter_window_attention" in names and install_drafter_window_attention(shell, stage):
        done.append("drafter_window_attention")
    done.extend(install_step_folds(shell, names, stage, environ))
    if "sm103_expert_stack" in names and install_sm103_expert_stack(shell):
        done.append("sm103_expert_stack")
    if "a2a_dispatch_tok" in names and install_a2a_dispatch_tok(shell):
        done.append("a2a_dispatch_tok")
    if "a2a_dispatch_lean" in names and install_a2a_dispatch_lean(shell):
        done.append("a2a_dispatch_lean")
    if "expert_tactic_rows" in names and install_expert_tactic_rows(shell, environ):
        done.append("expert_tactic_rows")
    if "cute_fc1" in names and install_cute_fc1(shell):
        done.append("cute_fc1")
    if "cute_fc1_early_release" in names and install_cute_fc1_early_release():
        done.append("cute_fc1_early_release")
    if "vocab_parallel_embed" in names:
        from . import mem_levers as _mem

        if _mem.install_vocab_parallel_embed(shell) is not None:
            done.append("vocab_parallel_embed")
    if "drafter_logit_fold" in names and stage == "post" and prebuild_drafter_logit_fold(shell):
        done.append("drafter_logit_fold")
    if "free_replaced_drafter_head" in names:
        from . import mem_levers as _mem

        if stage == "load":
            _mem.record_drafter_head(shell)
        elif _mem.free_replaced_drafter_head(shell) is not None:
            done.append("free_replaced_drafter_head")
    return tuple(done)


def install_drafter_window_attention(shell: Any, stage: str = "post") -> bool:
    """``drafter_window_attention``: wrap the loaded drafter's VANILLA block attention
    (``kernels/drafter_window_attention``). Returns True when this call wrapped it (False: already wrapped, or no
    drafter yet at the "load" stage).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts, or a drafter the wrapper cannot take; at the
            "post" stage, when there is still no drafter.
    """
    lm = getattr(shell, "llm", shell)
    config = getattr(lm, "model_config", None) or getattr(shell, "model_config", None)
    spec = _dispatch.speculation_of(getattr(config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_window_attention needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    draft = getattr(lm, "draft_model", None)
    if draft is None:
        if stage == "post":
            raise ValueError(
                f"{_dispatch.TAG} dep8 gen lever drafter_window_attention: no drafter after the load"
            )
        return False
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    from .kernels import drafter_window_attention as _dwa

    if isinstance(getattr(draft, "_dflash_flash_attention", None), _dwa.DrafterWindowAttention):
        return False
    why = _dwa.wrap(draft, bool(get_env_enable_pdl()))
    if why is not None:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever drafter_window_attention cannot serve: {why}"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever drafter_window_attention installed: the drafter's windowed block attention "
        f"runs the TEP window ops (wide at {_dwa.WIDE_ROWS[0]}..{_dwa.WIDE_ROWS[1]} block rows, one-request below; "
        "other calls FlashAttention-2) (GEN LEVER, not bitwise FA2: error-gated against float64)"
    )
    return True


#: The gen levers ``kernels/step_fold`` installs on the DFlash worker.
STEP_FOLD_LEVERS = ("verify_fold", "path_walk_tail", "store_fold")


def install_step_folds(
    shell: Any, names: Tuple[str, ...], stage: str = "post", environ: Mapping[str, str] = os.environ
) -> Tuple[str, ...]:
    """``verify_fold`` / ``path_walk_tail``: re-class the DFlash worker for the folded step bookkeeping
    (``kernels/step_fold``). At the "load" stage it only checks the deployment (the drafter's selector is read after
    the drafter's weights load); installs at "post". Returns the levers this call turned on (rank-local, idempotent).
    ``store_fold`` is skipped (one WARNING at "post") unless ``STORE_FOLD_VALIDATED_ENV`` is "1" (the port gate).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts; at "post", without a spec worker (or, for
            ``path_walk_tail``, a drafter with a DFlash 2 candidate selector), or on a worker the folds cannot take
            (``step_fold.unsupported_reason``).
    """
    wanted = tuple(name for name in STEP_FOLD_LEVERS if name in names)
    if not wanted:
        return ()
    lm = getattr(shell, "llm", shell)
    config = getattr(lm, "model_config", None) or getattr(shell, "model_config", None)
    spec = _dispatch.speculation_of(getattr(config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever {','.join(wanted)} needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    if stage != "post":
        return ()
    aligned_mode_notes(getattr(config, "spec_config", None), wanted)
    if "store_fold" in wanted and environ.get(STORE_FOLD_VALIDATED_ENV, "0") != "1":
        logger.warning(
            f"{_dispatch.TAG} dep8 gen lever store_fold skipped: its length kernel empties the dummy slot as the base "
            f"DFlash commit does and has not been validated on a GPU in this tree (set {STORE_FOLD_VALIDATED_ENV}=1 "
            "after its tests pass); folded steps store through the built-in statements"
        )
        wanted = tuple(name for name in wanted if name != "store_fold")
        if not wanted:
            return ()
    worker = getattr(lm, "spec_worker", None)
    draft = getattr(lm, "draft_model", None)
    selector = getattr(draft, "candidate_selector", None)
    if worker is None or ("path_walk_tail" in wanted and selector is None):
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever {','.join(wanted)} needs the DFlash worker (and, for path_walk_tail, a "
            f"DFlash 2 drafter with a candidate selector) after the load (worker {type(worker).__name__}, drafter "
            f"{type(draft).__name__}, selector {type(selector).__name__})"
        )
    from .kernels import step_fold as _step_fold

    flags = {
        "verify_fold": "_fold_verify",
        "path_walk_tail": "_fold_path_walk_tail",
        "store_fold": "_fold_store",
    }
    before = {name: bool(getattr(worker, flags[name], False)) for name in wanted}
    walk = "path_walk_tail" in wanted
    if not _step_fold.install(
        worker,
        path_walk_tail=walk,
        verify_fold="verify_fold" in wanted,
        store_fold="store_fold" in wanted,
        tep_package=TEP_PACKAGE if walk else None,
        top_k=int(selector.top_k) if walk else None,
        positions=int(worker.max_draft_len) if walk else None,
    ):
        return ()
    done = tuple(name for name in wanted if not before[name])
    logger.info(
        f"{_dispatch.TAG} dep8 gen levers {','.join(done)}: DFlash worker re-classed as {type(worker).__name__} "
        + (
            "(verify_fold: acceptance + step bookkeeping in one launch, built at the first eager sampler call) "
            if "verify_fold" in done
            else ""
        )
        + (
            f"(path_walk_tail: the TEP draft_path_walk_tail, top-k {int(selector.top_k)}, K "
            f"{int(worker.max_draft_len)}, "
            "built at install) "
            if "path_walk_tail" in done
            else ""
        )
        + "(GEN LEVER, bitwise the built-in step)"
    )
    return done


def install_dense_lt_algos(
    tunable: Any = None, capability: Optional[Tuple[int, int]] = None, rows: bool = False
) -> int:
    """``dense_lt_algos``: TunableOp on, lookup only, with GB300's cuBLASLt picks for the decode dense projections
    (``kernels/dense_lt_algos``); ``rows`` (``dense_lt_rows``) adds ``RESULTS_ROWS``. Rank-local; every rank of a GB300
    gen loads the same table. Returns the entry count.

    Raises:
        ValueError: on another device, or when TunableOp refuses the table (``kernels.dense_lt_algos.install``).
    """
    from .kernels import dense_lt_algos as _lt

    loaded = _lt.install(tunable=tunable, capability=capability, rows=rows)
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever dense_lt_algos{' + dense_lt_rows' if rows else ''}: TunableOp lookup-only "
        f"(tuning off, nothing recorded or written) with {len(loaded)} GB300 cuBLASLt picks: "
        + ", ".join(f"{params} -> {algo.split('_splitk')[0]}" for _, params, algo in loaded)
        + " (GEN LEVER, bitwise the served GEMMs"
        + (", RESULTS_ROWS included" if rows else "")
        + ")"
    )
    return len(loaded)


def install_softcap_fused(model_config: Any) -> None:
    """``softcap_fused``: ``MuseSparkOpenLogitsProcessor`` (the target's processor, shared with the DFlash drafter) runs
    the base processor's row selection and head call verbatim, then the ``softcap`` op instead of the FP32 cast and the
    four-op epilogue (process-wide, idempotent). The head may be the full head or the vocab-parallel head's
    (raw BF16 full-vocabulary logits either way).

    Raises:
        ValueError: on a deployment that is not DFlash with 7 drafts.
    """
    spec = _dispatch.speculation_of(getattr(model_config, "spec_config", None))
    if spec != DFLASH_KEY:
        raise ValueError(
            f"{_dispatch.TAG} dep8 gen lever softcap_fused needs DFlash with 7 drafts ({DFLASH_KEY}); "
            f"this deployment's speculation is {spec!r}"
        )
    import torch

    from tensorrt_llm._torch.models import modeling_musespark_open as _mso
    from tensorrt_llm._utils import nvtx_range

    from .ops.head.softcap import softcap

    cls = _mso.MuseSparkOpenLogitsProcessor
    if getattr(cls, "_d8_softcap_fused", False):
        return
    original = cls.forward

    def fused_forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
        # Only the built-in class itself: a processor the dep8 fast paths re-classed keeps its own path (which may call
        # this class's forward explicitly: no recursion through the lever).
        if type(self) is not cls:
            return original(self, hidden_states, lm_head, attn_metadata, return_context_logits)
        # The base LogitsProcessor.forward's selection and head call, statement for statement, without its FP32 cast
        # (folded into the softcap op, which reads the BF16 logits).
        with nvtx_range("LogitsProcessor"):
            if not return_context_logits:
                if attn_metadata is not None:
                    last_tokens = (
                        torch.cumsum(attn_metadata.seq_lens_cuda, dim=0, dtype=torch.long) - 1
                    )
                    hidden_states = hidden_states[last_tokens]
                else:
                    hidden_states = hidden_states[-1]
            logits = lm_head(hidden_states)
        out = softcap(logits, self.logit_multiplier, self.soft_cap)
        # Engagement (host only, also under CUDA-graph capture): the served processor reached the op.
        logger.info_once(
            f"{_dispatch.TAG} dep8 gen lever softcap_fused in use: first logits epilogue on the softcap op "
            f"({tuple(logits.shape)} {logits.dtype} -> FP32)",
            key="musespark_open.dep8.softcap_fused.first_call",
        )
        return out

    fused_forward._d8_original = original
    cls.forward = fused_forward
    cls._d8_softcap_fused = True
    logger.info(
        f"{_dispatch.TAG} dep8 gen lever softcap_fused: the logits epilogue of "
        f"MuseSparkOpenLogitsProcessor (target and "
        "DFlash drafter calls) runs the one-kernel softcap op (GEN LEVER, bitwise the five-op chain)"
    )

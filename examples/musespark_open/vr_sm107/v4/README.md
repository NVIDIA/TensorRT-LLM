# MuseSpark-open on VR (sm_107): v4 disaggregated settings

Env layers for disaggregated serving with TEP4 context servers and TEP8 generation servers: the context host path,
Mooncake store, session lease, store host donors, pinned load copies and the context attention / MoE levers. Every code
switch is default off; the files below turn on the settings these deployments use. Nothing here is specific to the
TEP4-ctx / TEP8-gen layout except the values themselves, so other layouts can layer their own files beside these.

## Layers (append in this order)

| file | role | what |
|---|---|---|
| `../decode_base_levers.env`, `../decode_small_batch.env`, `../decode_v3_levers.env`, `../decode_large_batch.env`, `../decode_wide256.env` | gen | the gen layers (see ../README.md); `gen_v3i_*.env` below are the composed per-class files |
| `gen_v3i_w.env` / `gen_v3i_b.env` / `gen_v3i_v1c.env` | gen | TEP8 gen class by max batch: 17-32 = w, 5-16 = b, 1-4 = v1c |
| `gen_v4_additions.env` | gen, frontend | GC every 30 s with automatic GC off; pinned load copies; gen donor buffer 24 GiB/GPU |
| `gen_v41_class_overrides.env` | gen | b class at max batch <= 8: VOCAB_PARALLEL_HEAD off; v1c class: exact one-cluster SWA block on |
| `ctx_v4_stack.env` | ctx | context stack: host path, lease gate (active ratio 0.75), ctx attention levers, pinned load, load retry 45 s, GC 30 s |
| `ctx_engine_16k.yaml` | ctx | max_num_tokens 16384 + breakable captures to 16384, free_gpu_memory_fraction 0.75, KV v2 / reuse / store connector fields |
| `disagg_mooncake_v4.env` | ctx, gen, master | lend ctx 967 / gen 1100 GiB stepped 256 GiB / 30 s, soft-pin off, chain memo rule, master hwm 0.95 / ratio 0.05 |
| `forced_al_perf.env` | ctx and gen | TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=3.05 on both roles, performance runs only |
| `gen_exk1c.env` + `expert_cubins_exk1c/` | gen | optional: expert FC1 / FC2 cubins (tile 8 / 16) through the TLLM_BMM_CUBIN_OVERRIDE_DIR hook; bitwise vs the embedded cubins; `TLLM_BMM_CUBIN_OVERRIDE_DIR=/app/tensorrt_llm/examples/musespark_open/vr_sm107/v4/expert_cubins_exk1c` (release image path) |
| `gen_dlc1rx.env` + `expert_cubins_dlc1rx/` | gen | optional, default off: die-local expert FC1 = `MUSESPARK_OPEN_DIE_LOCAL_EXPERTS=fc1` (die-alternating FC1 stacks) + the exk1c set with the die-local tile-8 FC1 through `TLLM_BMM_CUBIN_OVERRIDE_DIR=/app/tensorrt_llm/examples/musespark_open/vr_sm107/v4/expert_cubins_dlc1rx`; bitwise; gen max batch 4-6 only |
| `gen_dlc2.env` + `expert_cubins_dlc2/` | gen | optional, default off: die-local expert FC1 + FC2 = `MUSESPARK_OPEN_DIE_LOCAL_EXPERTS=fc12` (die-alternating FC1 and FC2 stacks) + the dlc1rx set with also the die-local tile-8 FC2 through `TLLM_BMM_CUBIN_OVERRIDE_DIR=/app/tensorrt_llm/examples/musespark_open/vr_sm107/v4/expert_cubins_dlc2`; bitwise; gen max batch <= 4 only |

## Settings per deployment

Common to all: ctx 16k at free_gpu_memory_fraction 0.75 (`ctx_engine_16k.yaml`), forced acceptance 3.05 on both roles,
the ctx attention levers (fmk SWA + APPEND, ctx_gemm_pin, ctx_bf16_moe_tile) and the keys of `ctx_v4_stack.env`,
lends 967 / 1100 GiB stepped, soft-pin off, GC 30 s, gen donor buffer 24 GiB/GPU, Mooncake master hwm 0.95 (global +
tenant) / eviction ratio 0.05, and chain memo = round(3.03 MB x C / ctx nodes) per ctx node.

| target interactivity | layout | gen max batch / class | client concurrency C | chain memo MB | specifics |
|---|---|---|---|---|---|
| ~290 | 3 ctx TEP4 : 4 gen TEP8 | 32 / w | 740 | 747 | |
| ~360 | 3 : 5 | 32 / w | 720 | 727 | |
| ~430 | 3 : 5 | 16 / b | 640 | 646 | |
| ~500 | 2 : 5 | 9 / b | 460 | 697 | |
| ~580 | 1 : 3 | 6 / b | 196 | 594 | VOCAB_PARALLEL_HEAD off |
| ~660 | 1 : 4 | 4 / v1c | 200 | 606 | one-cluster SWA exact on |
| ~800 | 1 : 7 | 2 / v1c | 212 | 642 | one-cluster SWA exact on |

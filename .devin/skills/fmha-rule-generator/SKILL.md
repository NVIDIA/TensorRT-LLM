---
name: fmha-rule-generator
description: Generate declarative FMHA kernel selection rules (fmha_rules.json) for a Modeling V2 target from a chosen candidate fmha_libs set, wire FmhaSelectionPolicy into TrtllmAttention/create_attention, and validate cache safety and decision tables.
---

# FMHA Kernel Selection Rule Generator

Use this skill when onboarding or optimizing a Modeling V2 target (`tensorrt_llm/_torch/modeling_v2/models/<family>/<model_core>/`) that chooses a candidate set of FMHA libraries (`fmha_libs`) and needs declarative kernel selection rules (`fmha_rules.json`) for `FmhaManager`.

## Inputs to Gather First

1. **Modeling V2 target directory**: `tensorrt_llm/_torch/modeling_v2/models/<family>/<model_core>/`.
2. **Chosen FMHA library set (`fmha_libs`)**: ordered candidate names registered with `@fmha_lib(...)` (or group aliases such as `"fallback"`), plus any target-local unregistered `Fmha` subclasses.
3. **Target hardware & model properties** (inspect `routing.py`, `modeling.py`, `weights.py`):
   - SM version(s) (`100`, `103`, `107`, `120`, `90`, ...)
   - Attention variant: MLA (`is_mla: true`) vs MHA/GQA (`is_mla: false`)
   - Head counts (`num_heads`, `num_kv_heads`), `head_dim`, `v_head_dim`
   - KV cache dtype (`auto`, `fp8`, `fp8_ds_mla`, `nvfp4`) and `has_fp8_kv_cache` / `has_fp4_kv_cache`
   - Sparse attention algorithm (`sparse_algorithm`), speculative decoding (`seq_len_q > 1`), sliding window, custom masks, `tokens_per_block`
4. **Optional benchmark data**: if the user provides kernel profiling or Pareto/latency tables, use those measured crossover thresholds as `evidence`.

## Step-by-Step Workflow

### Step 1: Extract Static Capabilities for ONLY the Candidate Set

Run the static catalog extractor (works without GPU or compiled bindings):

```bash
python3 scripts/fmha_selection/extract_fmha_catalog.py \
  --libs "<comma-separated-fmha-libs>" \
  --format markdown
```

Record:
- Which phases each candidate serves (`context`, `generation`, `mla_context`, `mla_generation`).
- Each library's `capabilities` (`supports_fp4_mla`, `supports_block_sparse_inputs`, `supports_variable_window`, `supports_deferred_prologue`, etc.).
- Exact line ranges of selection methods (`_is_available`, `_is_supported`, `_is_supported_with_reason`, `_is_perf_favorable`, `is_phase_supported`).

### Step 2: Inspect Selection & Performance Gates in Candidate Sources

Read the extracted selection methods for each candidate library in `tensorrt_llm/_torch/attention/backends/fmha/*.py` (and relevant native C++ checks in `cpp/tensorrt_llm/thop/` when needed). Extract:
- Hard correctness gates (SM version, head dims, KV cache dtype, page size, sparse/mask/spec-dec restrictions).
- Performance win-region thresholds (for example, `CuteDslMlaFmha._PERF_MIN_BATCH_FP8`, `PrimsTSFmha._is_perf_favorable`, `XqaFmha` vs `MmhaFmha`).
- JIT / warmup trade-offs (for example, excluding `prims_ts` on SM100/SM103 dense MLA decode to avoid cold-cache compile stalls).

### Step 3: Author `<target_dir>/fmha_rules.json`

Follow schema version `1` (see `scripts/fmha_selection/examples/deepseek_r1_sm10x_fmha_rules.json` and `tensorrt_llm/_torch/attention/backends/fmha/selection.py`):

- **`schema_version`**: `1`
- **`name`**: concise identifier (e.g. `"deepseek_r1_sm10x_mla"`)
- **`model_target`**: `"<family>/<model_core>"`
- **`fmha_libs`**: the target's ordered base candidate list (always include safe fallback libraries such as `"fallback"` or `"trtllm_gen"` at the end).
- **`rules`**: minimal, non-overlapping list of `FmhaSelectionRule` objects:
  - `id`: stable snake_case identifier (used by incremental updates — never auto-number like `rule_1`).
  - `phase`: `"context"`, `"generation"`, or omit/`null` for whole-batch rules.
  - `priority`: integer (higher wins; use bands like `200` for arch-specific overrides, `170-190` for shape/batch crossover rules, `140-160` for regime defaults, `100-130` for broad phase defaults).
  - `when`: only specify predicates that actually govern the decision. Supported keys:
    - Static: `sm_versions`, `is_mla`, `num_heads`, `min_num_heads`, `max_num_heads`, `num_kv_heads`, `head_dims`, `v_head_dims`, `kv_cache_dtypes`, `has_fp8_kv_cache`, `has_fp4_kv_cache`, `sparse_algorithms`, `tokens_per_block`, `min_beam_width`, `max_beam_width`.
    - Dynamic (cache-key aligned): `attention_input_types`, `min_context_batch_size`, `max_context_batch_size`, `min_generation_batch_size`, `max_generation_batch_size`, `min_generation_seq_len_q`, `max_generation_seq_len_q`, `generation_rows_uniform`, `attention_mask_types`, `q_dtypes`, `output_dtypes`, `use_spec_decoding`, `has_variable_window`, `has_block_sparse_inputs`, `has_skip_softmax_prefill`, `has_skip_softmax_decode`, `sage_attn_smooth_v`, `deferred_prologue`.
  - `prefer`: ordered preferred candidate names from `fmha_libs`. `FmhaManager` still enforces `fmha.is_supported(...)` and automatically falls back through the remaining candidates if a preferred library declines a request.
  - `exclude`: optional list of libraries to suppress in this regime (only use when a library must not be tried even if supported, e.g. cold JIT compile or known perf regression).
  - `rationale`: concise 1-2 sentence explanation of why this rule exists.
  - `derived_from`: **REQUIRED** list of `"<repo-relative-file>::<Class>.<method>"` or `"<repo-relative-file>"` citations. This is what enables exact incremental updates when FMHA code changes.
  - `evidence`: code symbol, guide section, or benchmark reference.
- **`tracked_sources`**: populate automatically using:

```bash
python3 scripts/fmha_selection/extract_fmha_catalog.py \
  --libs "<comma-separated-fmha-libs>" \
  --tracked-sources-only
```

### Step 4: Wire Into the Modeling V2 Target

In the target's `modeling.py` (or attention builder), load the sibling `fmha_rules.json` via `load_target_fmha_config`:

```python
from pathlib import Path
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm._torch.modeling_v2._fmha_selection import load_target_fmha_config

fmha_cfg = load_target_fmha_config(
    Path(__file__).resolve().parent,
    # extra_libs=(TargetLocalFmha,),  # optional unregistered target-only Fmha classes
)
attn = create_attention(
    "TRTLLM",
    layer_idx=layer_idx,
    num_heads=num_heads,
    head_dim=head_dim,
    num_kv_heads=num_kv_heads,
    **fmha_cfg.attention_kwargs(),
)
```

Note on cache safety: `FmhaManager` automatically merges every `min_*` / `max_*` batch-size and `seq_len_q` threshold from `FmhaSelectionPolicy` into its per-manager selection cache grid, preventing bucket aliasing.

### Step 5: Validate, Simulate, and Verify Freshness

Run both checks before finishing:

```bash
python3 scripts/fmha_selection/validate_rules.py <target_dir>/fmha_rules.json --simulate
python3 scripts/fmha_selection/detect_fmha_changes.py --rules <target_dir>/fmha_rules.json --format markdown
```

Confirm:
1. `validate_rules.py` reports `[OK]` with zero errors and no unintended shadowed rules.
2. The simulated decision table matches the intended kernel priority across SM versions, phases, batch sizes, and `seq_len_q`.
3. `detect_fmha_changes.py` exits `0` (zero fingerprint drift).
4. Add or update unit test assertions verifying `FmhaManager.select` and `explain_selection` for the new policy's key boundaries.

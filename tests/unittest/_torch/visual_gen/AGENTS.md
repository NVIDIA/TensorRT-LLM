# AGENTS.md — VisualGen unit tests

Scope: this directory and everything under it (`tests/unittest/_torch/visual_gen/`,
including `multi_gpu/`, `kernels/`, `sparse_attention/`). Supplements the repo-root
`AGENTS.md`.

## `pytest.skip` policy

A VisualGen test that cannot run because a resource CI is expected to provide is
missing must **fail loudly**, not `pytest.skip` — a silent skip reports green and
hides a non-working test from CI. This covers missing model checkpoints, unbuilt or
unimportable first-party modules, and missing compiled TRT-LLM ops. For example,
resolve checkpoints from `LLM_MODELS_ROOT` via
`from utils.llm_data import get_checkpoint`, which raises `FileNotFoundError` when the
model is absent — don't guard the test with `if not os.path.exists(ckpt): pytest.skip(...)`.

Skips are only for genuine environment gating a run legitimately can't satisfy:
platform (`sys.platform`), hardware capability (CUDA / SM / arch), GPU count, and
per-test config/workload preconditions. When a condition couples such a gate with a
disallowed one, keep the gate as a skip and fail only on the resource half.

## Multi-GPU execution

- **Check pool scope.** In `multi_gpu/`, prefer
  [`run_distributed`](multi_gpu/_worker_pool.py) over spawning ranks for
  every test. Before using it elsewhere, verify that the pytest hooks for
  deadlines, failure cleanup and pool lifetime apply to that directory.
- **Isolate rank state.** Check the pool's “Reset between tests” contract.
  Use `reuse=False` for changes outside that contract, including changes to
  global backend flags. Restore temporary overrides even on failure.
- **Check actual reuse.** `_acquire` replaces a cached pool when its
  worker-visible environment or `sys.path` differs from the spawn snapshot.
  A per-test cache directory such as `XDG_CACHE_HOME` can cause a respawn
  if it is part of that snapshot. Only exclude a per-test setting when
  workers receive its current value for each task and reset any derived
  state. Verify that consecutive tests reuse the same ranks without sharing
  cached results.

## CI test-db registration (batch vs. separate)

Several VisualGen unit-test directories are registered as directory-level batches in `tests/integration/test_lists/test-db/l0_cpu.yml` (`unittest/_torch/visual_gen/`, `multi_gpu`, `sparse_attention`, `modeling_v2/models/minimax_h3`, `unittest/evaluate/visual_gen/`) and `l0_b200.yml` (`modeling_v2/catalog/quantization`, `sparse_attention/{vsa,sol}`, `modeling_v2/models/minimax_h3/{components,ops,h3_pipeline/ops,kernels}`). Under `-m cpu_only`, `pytest_ignore_collect` skips files without `pytest.mark.cpu_only` before import.

- **Use the directory batch by default.** Avoid adding a duplicate single-file
  entry. For CPU tests, put `@pytest.mark.cpu_only` in the test file itself
  and verify collection with `-m cpu_only`. Leave GPU cases unmarked by
  `cpu_only`.
- **Keep separate (add `--ignore=<path>` to the parent directory batch and register a standalone entry) when any of the following holds:**
  - **Slow or subprocess-spawning files:** tests that launch child processes or dominate shard wall time (e.g., `test_executor_lifecycle.py`, `test_session_executor.py`, `multi_gpu/test_worker_pool.py`, `components/test_trtllm_attention.py`, `components/test_dense_attention.py`).
  - **Process-global side effects:** files that mutate `os.environ` at import time (such as `TLLM_DISABLE_MPI`) or retain CUDA/process state across modules.
  - **CBTS single-file narrowing or partial selectors:** files mapped individually by `jenkins/scripts/cbts/cbts/rules/visual_gen.py` (catalog attention/GEMM, multi-GPU-only files, `test_dependencies.py`, `test_native_cmake.py`) or `file.py::test_name` selectors.
  - **Per-entry options:** tests requiring `ISOLATION` or a custom `TIMEOUT (...)`.

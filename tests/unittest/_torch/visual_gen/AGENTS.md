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

## Multi-GPU execution and CPU-only markers

- **Use the rank worker pool.** Prefer `multi_gpu._worker_pool.run_distributed` with default `reuse=True` over raw `mp.spawn` for multi-GPU unit tests. Restore any rank-local state the pool does not reset, and use `reuse=False` only when a test genuinely requires fresh ranks.
- **Keep worker-visible environment and `sys.path` stable.** `_worker_pool._spawn_snapshot()` retires and respawns the pool whenever parent `os.environ` or `sys.path` changes. For private caches in `autouse` fixtures, allocate a session-scoped `tmp_path_factory` directory and reset the relevant files and in-memory state per test instead of mutating `os.environ` per test.
- **Mark pure-CPU tests explicitly.** Add an explicit `pytest.mark.cpu_only` in the test file for CPU-only cases and verify collection under `-m cpu_only`.

## CI test-db registration (batch vs. separate)

Several VisualGen unit-test directories are registered as directory-level batches in `tests/integration/test_lists/test-db/l0_cpu.yml` (`unittest/_torch/visual_gen/`, `multi_gpu`, `sparse_attention`, `modeling_v2/models/minimax_h3`, `unittest/evaluate/visual_gen/`) and `l0_b200.yml` (`modeling_v2/catalog/quantization`, `sparse_attention/{vsa,sol}`, `modeling_v2/models/minimax_h3/{components,ops,h3_pipeline/ops,kernels}`). Under `-m cpu_only`, `pytest_ignore_collect` skips files without `pytest.mark.cpu_only` before import.

- **Default (let the directory batch collect it):** Place a new test under an already-batched directory with `@pytest.mark.cpu_only` (for CPU) or without it (for GPU) and do not add a duplicate single-file entry.
- **Keep separate (add `--ignore=<path>` to the parent directory batch and register a standalone entry) when any of the following holds:**
  - **Slow or subprocess-spawning files:** tests that launch child processes or dominate shard wall time (e.g., `test_executor_lifecycle.py`, `test_session_executor.py`, `multi_gpu/test_worker_pool.py`, `components/test_trtllm_attention.py`, `components/test_dense_attention.py`).
  - **Process-global side effects:** files that mutate `os.environ` at import time (such as `TLLM_DISABLE_MPI`) or retain CUDA/process state across modules.
  - **CBTS single-file narrowing or partial selectors:** files mapped individually by `jenkins/scripts/cbts/cbts/rules/visual_gen.py` (catalog attention/GEMM, multi-GPU-only files, `test_dependencies.py`, `test_native_cmake.py`) or `file.py::test_name` selectors.
  - **Per-entry options:** tests requiring `ISOLATION` or a custom `TIMEOUT (...)`.

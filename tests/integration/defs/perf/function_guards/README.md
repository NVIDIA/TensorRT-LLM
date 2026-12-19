# Performance Function Guard Tests

## Purpose

Function guard tests check deterministic performance invariants at the Python module
boundary. Examples include cache reuse, zero-copy tensor aliasing, deferred work,
and bounded per-step scans. They complement two existing layers:

- **Module perf tests** (`tests/integration/defs/perf/host_perf/`): measure CPU call latency.
- **End-to-end perf tests** (`tests/integration/defs/perf/test_perf.py`): benchmark full-model throughput and latency.

Function guards check observable behavior rather than wall-clock timings. They run
in seconds without model weights or timing noise.

## Running Locally

Run all function guards from the repository root:

```bash
pytest tests/integration/defs/perf/function_guards/ -v
```

Run CPU-only function guards only:

```bash
pytest tests/integration/defs/perf/function_guards/ -m cpu_only -v
```

## Daily Pipeline Reporting

Daily QA pipelines select these tests through
`tests/integration/test_lists/qa/llm_perf_function_guards.yml`.

Set `PERF_GUARD_REPORT_JSON` to write a per-card JSON summary after the session.
Leave the variable unset to skip file output.

```bash
PERF_GUARD_REPORT_JSON=/tmp/function_guards_report.json \
    pytest tests/integration/defs/perf/function_guards/ -v
```

## Adding a New Guard Test

1. Add a standalone `test_<mechanism>.py` file in this directory.
2. Do not import fixtures from `tests/unittest/conftest.py`.
3. Add `pytest.mark.function_guard(card="<card-id>", revision=<rev>)` to `pytestmark`.
4. Add `pytest.mark.cpu_only` when the test does not require a GPU.
5. Keep an independent correctness oracle alongside each work or state assertion.
6. Collect the tests from `tests/integration/defs` with `pytest --collect-only -q perf/function_guards`.
   Add the full node IDs, including parameter IDs, to
   `tests/integration/test_lists/qa/llm_perf_function_guards.yml`.

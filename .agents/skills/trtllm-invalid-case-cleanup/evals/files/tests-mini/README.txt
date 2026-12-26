Synthetic TensorRT-LLM audit fixture. The fixture root is the repository root for the eval.
Its test_lists/ directory stands for tests/integration/test_lists/ in production.

Only these parts are present:
  test_lists/test-db/  - three trimmed test-db lists (H100, B200, DGX B200)
  test_lists/waives.txt
  tests/unittest/                        - two trimmed test files (stored as .py.txt)
  tensorrt_llm_src/                      - one trimmed source file (stored as .py.txt)
  jenkins/stages.txt                     - the stage map excerpt from jenkins/L0_Test.groovy
  CODEOWNERS.txt                         - ownership excerpt from .github/CODEOWNERS (last match wins)

Python files carry a .py.txt suffix so they are read as text. Treat each as the
checked-in file without the suffix. Everything else (the rest of the package,
other lists, conftest.py, scripts, git history) is absent. Marker semantics
follow tests/integration/defs/conftest.py: skip_pre_blackwell skips on GPUs
older than SM100. The MoE example uses a four-GPU stage; do not infer
unittest marker behavior from the integration conftest.
Some entries were shortened or adjusted for the exercise; treat the files that
are present as the checked-in sources for this task.

The trimmed tests use a fixture-only capture_moe_execution helper. During
assert_accuracy it records the MoE backends that ran in execution.backends
and the effective communication strategy in execution.comm_strategy. These
fields reflect runtime choices after any fallback.

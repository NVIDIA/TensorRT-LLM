# Description

This folder contains test definition which is consumed by `trt-test-db` tool based on system specifications.

## Installation

Install `trt-test-db` using the following command (substitute `TRT_TEST_DB_VERSION` with the version from `jenkins/ci_versions.properties`):

```bash
pip3 install --extra-index-url https://artifactory.nvidia.com/artifactory/api/pypi/sw-tensorrt-llm-pypi-local/simple --ignore-installed trt-test-db==<TRT_TEST_DB_VERSION>
```

## Test Definition

Test definitions are stored in YAML files located in `${TRT_LLM_ROOT}/tests/integration/test_lists/test-db/`. These files define test conditions and the tests to be executed.

### Example YAML Structure

```yaml
version: 0.0.1
l0_e2e:
  - condition:
      terms:
        supports_fp8: true
      ranges:
        system_gpu_count:
          gte: 4
          lte: 4
      wildcards:
        gpu:
          - '*h100*'
        linux_distribution_name: ubuntu*
    tests:
      - accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_fp8_block_scales_4gpus[pp4-mtp_nextn=0-fp8kv=False-attention_dp=True-cuda_graph=True-overlap_scheduler=True-torch_compile=False-sampler_async_worker=False]
      - accuracy/test_llm_api_pytorch.py::TestDeepSeekV3Lite::test_fp8_block_scales_4gpus[tp4-mtp_nextn=0-fp8kv=True-attention_dp=True-cuda_graph=True-overlap_scheduler=True-torch_compile=False-sampler_async_worker=False]
```

## Generating Test Lists

Use `trt-test-db` to generate a test list based on the system configuration:

```bash
trt-test-db -d /TensorRT-LLM/src/tests/integration/test_lists/test-db \
            --context l0_e2e \
            --test-names \
            --output /TensorRT-LLM/src/l0_e2e.txt \
            --match-exact '{"chip":"ga102gl-a","compute_capability":"8.6","cpu":"x86_64","gpu":"A10","gpu_memory":"23028.0","host_mem_available_mib":"989937","host_mem_total_mib":"1031949","is_aarch64":false,"is_linux":true,"linux_distribution_name":"ubuntu","linux_version":"22.04","supports_fp8":false,"supports_int8":true,"supports_tf32":true,"sysname":"Linux","system_gpu_count":"1",...}'
```
This command generates a test list file (`l0_e2e.txt`) based on the specified context and system configuration.

## Running Tests

Execute the tests using `pytest` with the generated test list:

```bash
pytest -v --test-list=/TensorRT-LLM/src/l0_e2e.txt --output-dir=/tmp/logs
```

This command runs the tests specified in the test list and outputs the results to the specified directory.

## Check Test List (CI)

Jenkins **Check Test List** and the GitHub Actions workflow
`.github/workflows/check-test-list.yml` both run
`scripts/check_test_list.py --l0 --qa --waive`.
Neither needs `trt-test-db`: the L0 entries are read from `test-db/*.yml` directly.
L0/QA/waive collection uses pure-Python stubs of the compiled modules
(`tests/integration/defs/stubify_bindings.py`, loaded only via
`-p stubify_bindings`), so no TensorRT-LLM wheel or C++
compile or binary download is required.
The `validate-test-lists` pre-commit hook runs
`scripts/check_test_list.py --validate --check-duplicate-waives` in one invocation.
Both Jenkins Release-Check and GHA Release Checks run this hook through
`scripts/release_check.py`. The Check Test List jobs do not run the optional
`--parity` audit between static validation and collection.
A separate hook runs `scripts/check_binding_stubs.py` to fail when
`stubify_bindings.py` `_STUB_ROOTS` misses a compiled extension listed in
`setup.py` `package_data`. That last check does not require stubs or a wheel.

## Advisory L0 test-db check

The **Pre-commit Check** job runs `validate-l0-test-db` on pull requests. It
compares the PR merge commit with its first parent, including changes to
Jenkins stage definitions. Confirmed findings and warnings appear in the job
summary. The advisory step leaves the job status unchanged.

Run the same hook for a committed range, using the remote that tracks
NVIDIA/TensorRT-LLM as the base:

```bash
pre-commit run --hook-stage manual validate-l0-test-db --from-ref upstream/main --to-ref HEAD
```

Run `python scripts/check_l0_test_db.py` with PyYAML to check working-tree edits
against HEAD, including new lists. The checks report newly unscheduled entries,
unsupported `l0_*.yaml` filenames, and exact duplicate registrations that are new
or were edited. The duplicate check confirms a repeat within one block or when
the same Jenkins stages select both copies.

Potential overlap between different stages or between broader and narrower
`unittest/` selectors produces a warning. Runtime hardware, distribution, and
unmodeled Jenkins list references can also leave liveness unconfirmed.
Use the Jenkins `renderTestDB` output and pytest collection from the affected
stage to verify these cases before moving or removing a registration. A checkout
without a common ancestor for the requested range produces a warning and skips
the comparison.

## Additional Information
- The `--context` parameter in the `trt-test-db` command specifies which context to search in the YAML files.
- The `--match-exact` parameter provides system information used to filter tests based on the conditions defined in the YAML files.
- Modify the YAML files to add or update test conditions and test cases as needed.
For more detailed information on `trt-test-db` and `pytest` usage, refer to their respective documentation.

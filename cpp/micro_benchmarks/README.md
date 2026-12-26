# Micro Benchmarks

This folder contains benchmarks for specific components in TRT-LLM,
using [google-benchmark](https://github.com/google/benchmark/tree/main)

## Building

To build add the `--micro_benchmark` flag to `build_wheel.py` or pass `-DBUILD_MICRO_BENCHMARKS=ON` to cmake

## Benchmark Documentations

### Mixture Of Experts Backend Benchmark

> [!CAUTION]
> Disclaimer this benchmark is intended for developers to help evaluating the impact of new optimisations. This benchmark does not meet the same quality standards as other parts of TRT-LLM. Please use with caution

Target `mixtureOfExpertsBackendBenchmark`

This benchmark covers the backend used by the `MixtureOfExperts` plugin. It allows you to benchmark different MOE
configurations without building a TRT engine.

Usage:

```bash
./mixtureOfExpertsBackendBenchmark

# or

./mixtureOfExpertsBackendBenchmark --input_file <JSON benchmark definition>
```

For more information see:

```
./mixtureOfExpertsBackendBenchmark --help
```

The `gen-moe-workload-file.py` is a helper script that can generate workload files for MOE benchmarks. This is useful
for sharing or comparing configurations, such as when generating a reproduction case for a performance bug

### MoE weight transfer benchmark

The `moeWeightTransferBenchmark` target compares two ways to copy one contiguous expert weight tensor from pinned host memory to a GPU.

- `Copy` transfers the original bytes.
- `PackOrCopy` assigns seven-bit codes to the 127 most frequent byte values.
  It stores other values as literal bytes.
  Each group of 256 codes has an offset into the literals.
  If the complete representation saves space, the benchmark copies it into device scratch memory.
  One CUDA warp per group then restores the original bytes in the destination.
  Otherwise, the benchmark copies the original bytes and reports `raw fallback`.

Run the synthetic cases with a single GPU.
The skewed input includes a partial group.
The uniform input tests the fallback.

```bash
./moeWeightTransferBenchmark --benchmark_repetitions=5
```

To test a local tensor, supply a binary file with the contiguous weight bytes.
The file must contain 1 byte to 1 GiB.
Exclude file headers and separate scale tensors.

```bash
./moeWeightTransferBenchmark --weights=expert.bin --benchmark_repetitions=5
```

Each case compares the destination with the original input before timing.
CUDA events measure the copy and any decoding on one stream.
The timed interval excludes allocation, host packing, staging into pinned memory, and verification.

- `bytes_per_second` uses the original tensor size.
- `h2d_bytes` counts the bytes that cross the link per iteration.
- `device_bytes` counts the output and any scratch buffer.
- `pack_ms` reports the host packing attempt outside the timed interval.

A smaller transfer can take longer if decoding costs more than the time saved on the link.
Use the results to evaluate repeated transfers of prepacked weights.
The benchmark does not run a model or change the online expert load balancer.

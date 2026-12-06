<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Custom Engines

This directory hosts external inference engines integrated with `trtllm-serve` over the single authoritative `trtllm.engine.v1` gRPC contract (`contracts/engine/v1/*.proto`).

Concrete custom engine implementations (such as C++ and Rust engines) will be onboarded in follow-up pull requests after open-source compliance review.

## Directory Layout

Each custom engine lives in its own top-level subdirectory using a flat, language-agnostic layout that accommodates both C++ and Rust engines without extra wrapper nesting:

```text
custom_engines/<engine-name>/
├── README.md        # Required: architecture boundary, minimal upstream delta list, Mode 1 (CPU) / Mode 2 (GPU) build & run commands
├── LICENSE / NOTICE # Required when vendoring upstream code: licenses and third-party notices for OSS compliance review
├── adaptor/         # Required: thin zero-GIL trtllm.engine.v1 gRPC server (CMakeLists.txt or Cargo.toml, mock/ for Mode 1)
├── <engine-core>/   # Native engine layout (e.g., C++ CMakeLists.txt + csrc/ + third_party/; Rust Cargo.toml + crates/ + csrc/)
└── tests/
    └── adaptor/     # Required: Mode 1 host-only CPU protocol unit tests + cross-language Python engine_client interop tests
```

## Integration Rules

Every engine added under `custom_engines/` must satisfy six hard rules:

1. **Single authoritative proto root (never duplicate `.proto` files)**:
   - Reference `contracts/engine/v1/*.proto` (`package trtllm.engine.v1;`) directly via `PROTO_ROOT` (defaulting to `${REPO_ROOT}/contracts`, overridable via `-DPROTO_ROOT` in CMake or `PROTO_ROOT` in Rust `build.rs` using `protox` + `tonic-prost-build`).
   - Reference the built-in Apache-2.0 health proto at `tensorrt_llm/executor/native/proto/grpc/health/v1/health.proto` (default `HEALTH_PROTO_DIR=${REPO_ROOT}/tensorrt_llm/executor/native/proto`).
   - Verify contract alignment against `tensorrt_llm/contracts/engine/v1/manifest.json` (`tree_digest`, checked via `python3 scripts/generate_contract_protos.py --check`).
2. **Thin zero-GIL native adaptor and columnar step-batch pipeline**:
   - Keep tokenization, detokenization, chat templates, and reasoning/tool parsers in the `trtllm-serve` frontend; pass only token IDs on the wire.
   - Implement the adaptor in a native language (C++ Callback API or Rust `tonic`) linked directly against the engine core, with zero `libpython` dependency (verify with `ldd <binary>`).
   - Emit one columnar `Frame` per step per session, enforce the O1 `SubmitAck` ordering barrier before any output row of a batch, and honor `consumed_frame_seq` flow-control backpressure rather than fanning out per-request channels inside the adaptor.
3. **Honest capability declaration and fail-fast admission**:
   - Declare all 21 capability groups (`CAP-01`..`CAP-21`) truthfully and reject unsupported fields or out-of-range values before scheduling via `SubmitAck.rejected` with standard `ErrorCode` values.
   - Populate `CAP-02 TokenizerFingerprint` consistently with the frontend's local tokenizer fingerprint (SHA-256 over key tokenizer files and real vocabulary metadata, not padded embedding dimensions).
   - Register standard `grpc.health.v1.Health` (`""`, `"liveness"`, `"readiness"`, `"inference"`) and populate `LoadInfo.sampled_at_unix_nanos` / `DpRankLoad.sampled_at_unix_nanos` (v1.1 P-2).
4. **Two-mode build and verification**:
   - **Mode 1 (host-only CPU, required)**: Build and test on a CPU-only machine without CUDA, GPUs, or model weights, covering both native protocol unit tests and cross-language interop tests against TensorRT-LLM's Python `engine_client`.
   - **Mode 2 (real GPU serving)**: Link the real GPU core and model weights, start the engine gRPC server, and serve OpenAI-compatible HTTP traffic through `trtllm-serve`:
     ```bash
     trtllm-serve <model> --engine-endpoint <host:port>
     ```
5. **Minimal, auditable upstream deltas**:
   - Trim unrelated upstream serving layers, scratch scripts, benchmarks, and stale docs.
   - Document every file modified relative to the upstream baseline commit in `custom_engines/<engine-name>/README.md`.
6. **Strict isolation from core TensorRT-LLM**:
   - Core `tensorrt_llm/`, `cpp/`, default CMake targets, and wheel packaging (`scripts/build_wheel.py`, `setup.py`, `docker/Dockerfile.multi`) must never import, link, traverse, or package anything under `custom_engines/`.

## Formatting, Linting, and Pre-Commit Policy

Do not add a repository-wide global exclusion for `^custom_engines/`. When onboarding a concrete engine, add targeted formatter exclusions in `.pre-commit-config.yaml` and `pyproject.toml` only for vendored external source subdirectories (such as `csrc/`, `crates/`, `third_party/`, and `reference/`) so upstream diffs stay small and auditable while security, license header, and secret-scanning pre-commit hooks remain active across the entire directory.

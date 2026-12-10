<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Host Offload + `SCM_RIGHTS` FD Sharing (`chunk_broker`)

## Introduction

Offloads huge read-only embedding/lookup tables to pinned host memory for zero-copy GPU reads (`_host_resident_empty`) and shares a single physical memory FD across same-node rank processes over an abstract Unix socket (`SCM_RIGHTS` with `SO_PEERCRED` verification), preventing host RAM duplication.

## Adoption Statistics

- **Models**: 1/13 (7.7%)
- **Targets**: 2/49 (4.1%)
- **Score**: 0.118
- **Adopted by**:
  - `qwen4_exp` (2): `qwen3_8_flash_next_fp8__sm_10x__default`, `qwen3_8_flash_next_nvfp4__sm_10x__default` (`chunk_broker.py`)

## Implementation Differences

- `chunk_broker.py` allocates a single `memfd` per model weight chunk on the elected owner rank, passes the FD to same-node peers over `AF_UNIX` `SCM_RIGHTS`, verifies UID via `SO_PEERCRED`, and elects a new owner cleanly if an earlier owner exits before serving starts.

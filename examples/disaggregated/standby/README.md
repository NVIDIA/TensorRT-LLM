<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Warm worker switching example

The proposed [fleet configuration](fleet.yaml) defines one group of eight GPUs across two nodes. Its primary profile runs one [TEP8 prefill worker](prefill-tep8.yaml). An operator can switch the group to two [TEP4 decode workers](decode-tep4.yaml) and choose when to switch back.

The [warm worker switching guide](../../../docs/source/features/warm-worker-switching.md) shows how to launch the fleet and request each switch.

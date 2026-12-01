# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-size TP collectives over CUDA IPC (PCIe P2P), graph-capturable (``ipc.py``; native code in
``csrc/ipcComm*``). See INTEGRATION.md.

Nothing is imported here: ``fake_ops.py`` imports ``ops.comm.fakes`` while the target library loads, before
``native.native_ops`` exists, so this package must not pull in ``ipc.py`` (which uses it).
"""

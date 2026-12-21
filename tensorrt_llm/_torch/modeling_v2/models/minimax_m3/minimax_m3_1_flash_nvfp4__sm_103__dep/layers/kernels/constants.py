# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch constants the decode-step kernels of this ModelCore share."""

#: Every decode-step kernel of this ModelCore launches with programmatic dependent launch: it waits for its predecessor
#: (griddepcontrol.wait) before reading what that predecessor wrote, so the launch is correct whatever the predecessor
#: does.
ENABLE_PDL = True

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0

add_visual_gen_native(ARCHS 107a SOURCES staticQuant.cu sharedCast.cu
                      conversionBindings.cpp)

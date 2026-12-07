# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 TP16 MTP7 with an opt-in fused verification kernel."""

import os

from tensorrt_llm._torch.modeling_v2 import disable_v2_by_default

from ..glm_5_3.modeling import Glm53ForCausalLM
from ..glm_5_3.modeling import Glm53Model as _Glm53Model
from .runner import Glm5Megakernel


class Glm53Model(_Glm53Model):
    def __init__(self, model_config):
        super().__init__(model_config)
        flag = os.environ.get("TRTLLM_GLM5_MEGAKERNEL", "0")
        if flag not in ("0", "1"):
            raise ValueError(f"TRTLLM_GLM5_MEGAKERNEL must be 0 or 1, got {flag!r}")
        self.use_fused = flag == "1"

    def prepare(self):
        super().prepare()
        if self.use_fused:
            self.runner = Glm5Megakernel(self.layers[:78], self.model_config.mapping)
            self.runner.prepare()


@disable_v2_by_default
class ModelingV2Glm53Nvfp4Sm103Tp16(Glm53ForCausalLM):
    model_cls = Glm53Model

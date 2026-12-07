from unittest.mock import patch

import pytest

from tensorrt_llm._torch.models.modeling_step3p7vl import Step3p7VLInputProcessor


def test_step3p7vl_rejects_untrusted_processor_before_dynamic_import():
    with patch(
        "tensorrt_llm._torch.models.modeling_step3p7vl.get_class_from_dynamic_module"
    ) as dynamic_import:
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            Step3p7VLInputProcessor("unused", object(), None, trust_remote_code=False)
    dynamic_import.assert_not_called()

from types import SimpleNamespace

import pytest
import transformers

from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config


def test_load_pretrained_config_strips_use_cache_for_openelm_auto_map(monkeypatch):
    config_dict = {
        "model_type": "openelm",
        "architectures": ["OpenELMForCausalLM"],
        "use_cache": True,
        "hidden_size": 128,
        "auto_map": {"AutoConfig": "configuration_openelm.OpenELMConfig"},
    }

    monkeypatch.setattr(
        transformers.PretrainedConfig,
        "get_config_dict",
        staticmethod(lambda *a, **kw: (dict(config_dict), {})),
    )

    def _raise_use_cache(*a, **kw):
        raise TypeError("OpenELMConfig.post_init() got an unexpected keyword argument 'use_cache'")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", staticmethod(_raise_use_cache))

    captured = {}

    class _FakeOpenELMConfig:
        rope_scaling = None

        @classmethod
        def from_dict(cls, d, **kw):
            captured["dict"] = d
            return SimpleNamespace(rope_scaling=None, model_type=d["model_type"])

    import transformers.dynamic_module_utils as dmu

    monkeypatch.setattr(dmu, "get_class_from_dynamic_module", lambda ref, path: _FakeOpenELMConfig)

    cfg = load_pretrained_config("apple/OpenELM-270M-Instruct", trust_remote_code=True)
    assert cfg.model_type == "openelm"
    assert "use_cache" not in captured["dict"]


def test_load_pretrained_config_reraises_unrelated_type_error(monkeypatch):
    monkeypatch.setattr(
        transformers.PretrainedConfig,
        "get_config_dict",
        staticmethod(lambda *a, **kw: ({"model_type": "llama", "architectures": []}, {})),
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(TypeError("unrelated error"))),
    )

    with pytest.raises(TypeError, match="unrelated error"):
        load_pretrained_config("some/model")

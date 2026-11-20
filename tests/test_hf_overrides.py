from __future__ import annotations

from src.gen.env import _HF_OVERRIDES, _olmo3_rope_override


class _Cfg:


    def __init__(self, rope_parameters):
        self.rope_parameters = rope_parameters


_NESTED = {
    "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
    "full_attention": {"rope_type": "yarn", "attention_factor": 1.2079441541679836,
                       "beta_fast": 32.0, "beta_slow": 1.0, "factor": 8.0,
                       "original_max_position_embeddings": 8192, "rope_theta": 500000},
}


def test_flattens_to_the_full_attention_entry():
    cfg = _olmo3_rope_override(_Cfg(dict(_NESTED)))

    assert cfg.rope_parameters["rope_type"] == "yarn"
    assert cfg.rope_parameters["factor"] == 8.0
    assert cfg.rope_parameters["rope_theta"] == 500000


def test_sliding_reconstruction_matches_the_models_own_config():

    cfg = _olmo3_rope_override(_Cfg(dict(_NESTED)))

    rebuilt = {"rope_type": "default", "rope_theta": cfg.rope_parameters["rope_theta"]}
    original = _NESTED["sliding_attention"]
    assert rebuilt["rope_type"] == original["rope_type"]
    assert float(rebuilt["rope_theta"]) == float(original["rope_theta"])


def test_noop_on_an_already_flat_config():
    flat = {"rope_type": "yarn", "rope_theta": 500000}
    assert _olmo3_rope_override(_Cfg(dict(flat))).rope_parameters == flat


def test_noop_when_config_has_no_rope_parameters():
    class _Bare:
        pass

    bare = _Bare()
    assert _olmo3_rope_override(bare) is bare


def test_override_is_registered_for_olmo3_paths():
    assert any(k in "models/olmo-3-7b-instruct" for k in _HF_OVERRIDES)


def test_unset_decode_knobs_are_absent_from_config_hash():


    from src.data.schema import Sampling
    assert Sampling(max_tokens=16384).model_dump(exclude_none=True) == {"max_tokens": 16384}
    old = Sampling(temperature=0.0, top_p=1.0, max_tokens=8192, seed=0)
    assert old.model_dump(exclude_none=True) == {
        "temperature": 0.0, "top_p": 1.0, "max_tokens": 8192, "seed": 0}


def test_max_tokens_is_required_because_vllms_default_is_16():


    from src.data.schema import Sampling
    assert Sampling().max_tokens == 1024, "max_tokens must keep a real default, never None"


def test_generation_config_auto_is_pinned_not_inherited():


    import inspect

    from src.gen import env
    src = inspect.getsource(env.make_llm)
    assert 'setdefault("generation_config", "auto")' in src


def test_engine_builds_from_the_models_own_sampling_defaults():


    import inspect

    from src.gen import env, sweep

    assert "llm.get_default_sampling_params()" in inspect.getsource(env.model_default_sampling)
    src = inspect.getsource(sweep.make_engine)
    assert "model_default_sampling(llm)" in src
    assert "SamplingParams(temperature=" not in src, (
        "constructing SamplingParams with decode fields bypasses generation_config.json")


def test_every_make_engine_call_site_unpacks_three():


    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for f in list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")):
        for m in re.finditer(r"^\s*(.+?)\s*=\s*make_engine\(", f.read_text(), re.M):
            names = [x.strip() for x in m.group(1).split(",")]
            assert len(names) == 3, f"{f.name}: unpacks {len(names)}, make_engine returns 3"


def test_renamed_olmo_checkpoint_gets_rope_fix(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from src.gen.env import make_llm

    checkpoint = tmp_path / 'elm-o7t-bio-p01'
    checkpoint.mkdir()
    (checkpoint / 'config.json').write_text(json.dumps({'model_type': 'olmo3'}))
    calls = []
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(
        LLM=lambda **kwargs: calls.append(kwargs) or kwargs))
    make_llm(str(checkpoint), backend=None)
    fix = calls[0]['hf_overrides']
    assert fix(_Cfg(dict(_NESTED))).rope_parameters == _NESTED['full_attention']
    custom = lambda config: config
    make_llm(str(checkpoint), backend=None, hf_overrides=custom)
    assert calls[1]['hf_overrides'] is custom


def test_config_detection_leaves_other_architectures_unchanged(tmp_path):
    import json
    from src.gen.env import _hf_override_for
    (tmp_path / 'config.json').write_text(json.dumps({'model_type': 'gemma4'}))
    assert _hf_override_for(str(tmp_path)) is None
    assert _hf_override_for('models/Olmo-3.1-32B-Think') is _olmo3_rope_override


def test_the_fast_sampler_is_kept_on_ampere_ada_and_hopper():
    from src.gen.env import _native_sampler_reason
    assert _native_sampler_reason([(8, 0)]) is None
    assert _native_sampler_reason([(8, 6), (8, 9), (9, 0)]) is None
    assert _native_sampler_reason([]) is None


def test_blackwell_or_an_unreadable_card_keeps_the_crash_fix():


    from src.gen.env import _native_sampler_reason
    assert "sm120" in _native_sampler_reason([(12, 0)])
    assert "sm100" in _native_sampler_reason([(8, 0), (10, 0)])
    assert _native_sampler_reason(None) is not None


def _decide(monkeypatch, caps, env=None):
    import src.gen.env as env_mod
    monkeypatch.setattr(env_mod, "_sampler_decided", False)
    monkeypatch.setattr(env_mod, "_gpu_capabilities", lambda: caps)
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    if env is not None:
        monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", env)
    env_mod._decide_sampler()
    import os
    return os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")


def test_the_switch_is_set_only_where_needed_and_never_over_an_explicit_choice(monkeypatch):
    assert _decide(monkeypatch, [(8, 0)]) is None
    assert _decide(monkeypatch, [(12, 0)]) == "0"
    assert _decide(monkeypatch, None) == "0"
    assert _decide(monkeypatch, [(12, 0)], env="1") == "1"  
    assert _decide(monkeypatch, [(8, 0)], env="0") == "0"


def test_capabilities_fall_back_to_nvidia_smi_without_nvml(monkeypatch):
    import subprocess
    import sys
    from src.gen.env import _gpu_capabilities
    monkeypatch.setitem(sys.modules, "pynvml", None)                  
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "8.0\n12.0\n"})())
    assert _gpu_capabilities() == [(8, 0), (12, 0)]

    def no_smi(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(subprocess, "run", no_smi)
    assert _gpu_capabilities() is None

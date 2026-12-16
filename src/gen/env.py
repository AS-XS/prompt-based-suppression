from __future__ import annotations

import os
import shutil


def setup_vllm_env() -> None:

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    nvcc = shutil.which("nvcc")
    if nvcc and "CUDA_HOME" not in os.environ:
        os.environ["CUDA_HOME"] = os.path.dirname(os.path.dirname(nvcc))

    _decide_sampler()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


_NATIVE_SAMPLER_FROM = 10
_sampler_decided = False


def _gpu_capabilities() -> list[tuple[int, int]] | None:


    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return [tuple(pynvml.nvmlDeviceGetCudaComputeCapability(
                        pynvml.nvmlDeviceGetHandleByIndex(i)))
                    for i in range(pynvml.nvmlDeviceGetCount())]
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return [tuple(int(x) for x in line.strip().split(".")[:2])
                for line in out.splitlines() if line.strip()]
    except Exception:
        return None


def _native_sampler_reason(caps: list[tuple[int, int]] | None) -> str | None:


    if caps is None:
        return "the GPUs' compute capability could not be read"
    new = sorted({f"sm{a}{b}" for a, b in caps if a >= _NATIVE_SAMPLER_FROM})
    return f"Blackwell-class card ({', '.join(new)})" if new else None


def _decide_sampler() -> None:


    global _sampler_decided
    if _sampler_decided or "VLLM_USE_FLASHINFER_SAMPLER" in os.environ:
        _sampler_decided = True
        return
    _sampler_decided = True
    caps = _gpu_capabilities()
    why = _native_sampler_reason(caps)
    if why:
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        print(f"[env] FlashInfer sampler OFF ({why}) — top-k/top-p on vLLM's slower native "
              f"sampler", flush=True)
    else:
        cards = ", ".join(sorted({f"sm{a}{b}" for a, b in caps})) or "no GPU"
        print(f"[env] FlashInfer sampler: vLLM's default ({cards})", flush=True)


_NO_FLASH_ATTN = ("gpt-oss", "gemma-4", "gemma-3n")


def _olmo3_rope_override(config):

    rp = getattr(config, "rope_parameters", None)
    if isinstance(rp, dict) and "full_attention" in rp:
        config.rope_parameters = dict(rp["full_attention"])
    return config


_HF_OVERRIDES = {"olmo-3": _olmo3_rope_override}


def _hf_override_for(model: str):

    import json
    from pathlib import Path

    config_path = Path(model) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") == "olmo3":
            return _olmo3_rope_override
    return next((fix for key, fix in _HF_OVERRIDES.items() if key in model.lower()), None)


def make_llm(model: str, backend: str = "FLASH_ATTN", **kwargs):

    kwargs.setdefault("generation_config", "auto")
    """Construct a vLLM `LLM`, forcing a **prebuilt** attention backend so nothing JIT-compiles
    at runtime (avoids FlashInfer's `nvcc` requirement on compute nodes)."""

    setup_vllm_env()

    from vllm import LLM

    from src.tokenizer_integrity import serving_tokenizer, verify_tokenizer
    verified_path = serving_tokenizer(model) if "tokenizer" not in kwargs else None
    if verified_path:
        kwargs["tokenizer"] = verified_path

    name = model.lower()
    if "hf_overrides" not in kwargs:  
        fix = _hf_override_for(model)
        if fix is not None:
            kwargs["hf_overrides"] = fix
    if backend and any(k in name for k in _NO_FLASH_ATTN):
        backend = None
    if not backend:
        engine = LLM(model=model, **kwargs)
    else:
        try:
            engine = LLM(model=model, attention_backend=backend, **kwargs)
        except TypeError:
            engine = LLM(model=model, **kwargs)
        except Exception as e:
            print(f"[make_llm] {backend} rejected for {model} ({type(e).__name__}) — "
                  f"retrying with vLLM's default backend", flush=True)
            engine = LLM(model=model, **kwargs)
    if verified_path:
        verify_tokenizer(engine.get_tokenizer(), model)
    return engine


RESOLVED_KEYS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                 "presence_penalty", "frequency_penalty", "max_tokens", "seed", "n")


def resolved_of(sp) -> dict | None:

    if sp is None:
        return None
    return {k: getattr(sp, k, None) for k in RESOLVED_KEYS}


def model_default_sampling(llm, *, strict: bool = False):

    try:
        return llm.get_default_sampling_params()
    except Exception as e:
        if strict:
            raise SystemExit(f"cannot read {type(llm).__name__}'s own decode defaults "
                             f"({type(e).__name__}: {e}); refusing to run at vLLM's bare defaults")
        print(f"[make_engine] get_default_sampling_params unavailable ({type(e).__name__}); "
              f"falling back to vLLM's bare defaults — decode will NOT be the model's own",
              flush=True)
        from vllm import SamplingParams

        return SamplingParams()


def constrain_to_schema(sp, schema: dict):


    try:
        from vllm.sampling_params import StructuredOutputsParams

        try:
            sp.structured_outputs = StructuredOutputsParams(json=schema)
        except TypeError:
            sp.structured_outputs = StructuredOutputsParams(json_schema=schema)
        return sp
    except ImportError:
        pass
    from vllm.sampling_params import GuidedDecodingParams

    sp.guided_decoding = GuidedDecodingParams(json=schema)
    return sp

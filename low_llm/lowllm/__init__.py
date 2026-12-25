from sys import platform

is_on_mac_os = False

if platform == "darwin":
    is_on_mac_os = True

if is_on_mac_os:
    try:
        from .lowllm_llama_mlx import AirLLMLlamaMlx
    except ImportError:
        # mlx is not installed — AirLLMLlamaMlx is legacy and not needed;
        # AutoModel now uses LowLLMBaseModel with device="mps" on macOS.
        pass
    # LowLLMBaseModel is the generic streaming backend used on macOS
    # (AutoModel.from_pretrained resolves to it by name at runtime).
    from .lowllm_base import AirLLMBaseModel
    from .auto_model import AutoModel
    from .utils import split_and_save_layers
    from .utils import NotEnoughSpaceException
    from .speculative import SpeculativeEngine, SpeculativeMetrics
    LowLLMBaseModel = AirLLMBaseModel
else:
    # Core entry points. These have no model-specific optional dependencies, so a plain
    # `import lowllm` always works as long as torch/transformers are installed.
    from .lowllm_base import AirLLMBaseModel
    from .auto_model import AutoModel
    from .utils import split_and_save_layers
    from .utils import NotEnoughSpaceException
    from .speculative import SpeculativeEngine, SpeculativeMetrics
    LowLLMBaseModel = AirLLMBaseModel

    # Dedicated subclasses for a handful of custom-architecture models. Some of them pull in
    # optional extras (e.g. the Baichuan tokenizer needs `sentencepiece`). Import them defensively
    # so a missing optional dependency for one niche family never breaks the whole package; the
    # generic LowLLMBaseModel path keeps working regardless.
    import warnings as _warnings

    for _name, _module in (
        ("AirLLMLlama2", ".lowllm"),
        ("AirLLMChatGLM", ".lowllm_chatglm"),
        ("AirLLMQWen", ".lowllm_qwen"),
        ("AirLLMQWen2", ".lowllm_qwen2"),
        ("AirLLMBaichuan", ".lowllm_baichuan"),
        ("AirLLMInternLM", ".lowllm_internlm"),
        ("AirLLMMistral", ".lowllm_mistral"),
        ("AirLLMMixtral", ".lowllm_mixtral"),
        ("AirLLMKimiK3", ".lowllm_kimi_k3"),
        ("AirLLMQwen3_5", ".lowllm_qwen3_5"),
    ):
        try:
            _mod = __import__(__name__ + _module, fromlist=[_name])
            globals()[_name] = getattr(_mod, _name)
        except Exception as _e:  # noqa: BLE001 - optional family, keep package importable
            _warnings.warn(
                f"lowllm: optional model class {_name} is unavailable ({_e}). "
                f"This only affects that specific model family; the generic streaming path still works."
            )


"""模型註冊表（延遲載入，避免未使用的重型依賴被 import）。"""
import importlib
from typing import List

from .base import AnomalyModel

_MODEL_PATHS = {
    "clip_zeroshot": "mvtec_bench.models.clip_zeroshot:CLIPZeroShot",
    "winclip": "mvtec_bench.models.winclip:WinCLIPModel",
    "anode_patchcore": "mvtec_bench.models.anode_patchcore:AnoDePatchCore",
}


def list_models() -> List[str]:
    return sorted(_MODEL_PATHS)


def create_model(name: str, **kwargs) -> AnomalyModel:
    if name not in _MODEL_PATHS:
        raise KeyError(f"Unknown model '{name}'. Available: {list_models()}")
    module_name, cls_name = _MODEL_PATHS[name].split(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls(**kwargs)

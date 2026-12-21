"""模型共用前處理 / 文字工具。"""
import gc
from typing import List, Sequence

import numpy as np
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def clean_category(category: str) -> str:
    """'metal_nut' -> 'metal nut'，用於 prompt。"""
    return category.replace("_", " ").strip()


def preprocess_images(
    images: Sequence[Image.Image],
    size: int,
    mean: Sequence[float] = CLIP_MEAN,
    std: Sequence[float] = CLIP_STD,
) -> np.ndarray:
    """PIL list -> (B,3,size,size) float32，已 resize 與 normalize。"""
    arrs: List[np.ndarray] = []
    for im in images:
        a = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        a = (a - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
        arrs.append(a.transpose(2, 0, 1))
    return np.stack(arrs).astype(np.float32)


def free_memory() -> None:
    """釋放 Python 與 CUDA 快取，供各模型 unload() 使用。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

"""所有模型共用介面。新增模型只需繼承 AnomalyModel 並註冊於 models/__init__.py。"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image


@dataclass
class Prediction:
    scores: np.ndarray                 # (B,) 影像層級異常分數，越大越異常
    maps: Optional[np.ndarray] = None  # (B,H,W) 像素層級異常圖；不支援則為 None


class AnomalyModel(ABC):
    name = "base"
    supports_pixel = False   # True 表示 predict 會回傳 (B,H,W) 異常圖

    def __init__(self, device: str = "cpu", **kwargs):
        self.device = device

    @abstractmethod
    def load(self) -> None:
        """載入權重（只做推論，不訓練）。"""

    @abstractmethod
    def predict(self, images: List[Image.Image], category: str) -> Prediction:
        """對一個 batch 的 PIL 影像輸出異常分數 / 異常圖。"""

    def is_ready(self) -> bool:
        """權重是否已實際載入（惰性載入的模型須覆寫，供測試與除錯使用）。"""
        return True

    def unload(self) -> None:
        """釋放資源（可選）；多模型連續評估時用來避免記憶體累積。"""


def validate_prediction(pred: Prediction, batch_size: int) -> None:
    """檢查模型輸出格式，錯誤時給出明確訊息（避免到指標計算才出現難懂的錯誤）。"""
    scores = np.asarray(pred.scores)
    if scores.shape != (batch_size,):
        raise ValueError(f"scores shape must be ({batch_size},), got {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN/inf")
    if pred.maps is not None:
        maps = np.asarray(pred.maps)
        if maps.ndim != 3 or maps.shape[0] != batch_size:
            raise ValueError(f"maps shape must be ({batch_size},H,W), got {maps.shape}")
        if not np.isfinite(maps).all():
            raise ValueError("maps contain NaN/inf")

"""CLIP Zero-shot：以 normal / anomalous 文字 prompt 比對。

影像分數：整張影像與兩組 prompt 的相似度 softmax 後的異常機率。
異常圖（pixel_maps=True）：多尺度滑動視窗裁切，各視窗同樣算異常機率，
再平均回每個像素（被越多視窗覆蓋的像素取平均）。
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

from .base import AnomalyModel, Prediction
from .utils import clean_category, free_memory

NORMAL_TEMPLATES = ["a photo of a {}.", "a photo of a flawless {}.", "a photo of a perfect {}."]
ANOMALY_TEMPLATES = ["a photo of a damaged {}.", "a photo of a {} with a defect.", "a photo of a broken {}."]


def build_prompts(category: str) -> Tuple[List[str], List[str]]:
    c = clean_category(category)
    return [t.format(c) for t in NORMAL_TEMPLATES], [t.format(c) for t in ANOMALY_TEMPLATES]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def anomaly_probability(
    image_feats: np.ndarray,
    normal_feats: np.ndarray,
    anomaly_feats: np.ndarray,
    logit_scale: float = 100.0,
) -> np.ndarray:
    """image_feats (N,D)；normal/anomaly_feats (K,D)。回傳 (N,) 的異常機率。"""
    img = l2_normalize(image_feats)
    t_n = l2_normalize(l2_normalize(normal_feats).mean(axis=0))
    t_a = l2_normalize(l2_normalize(anomaly_feats).mean(axis=0))
    logits = logit_scale * np.stack([img @ t_n, img @ t_a], axis=1)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return (e[:, 1] / e.sum(axis=1)).astype(np.float32)


def window_boxes(size: int, scales: Sequence[int] = (2, 3)) -> List[Tuple[int, int, int, int]]:
    """多尺度滑動視窗 (x0,y0,x1,y1)：視窗邊長 = size/scale，步幅為視窗的一半，並確保涵蓋影像邊緣。"""
    boxes: List[Tuple[int, int, int, int]] = []
    for s in scales:
        win = size // s
        stride = max(win // 2, 1)
        starts = list(range(0, size - win + 1, stride))
        if starts[-1] != size - win:
            starts.append(size - win)
        boxes += [(x, y, x + win, y + win) for y in starts for x in starts]
    return boxes


def accumulate_window_scores(scores: np.ndarray, boxes: Sequence[Tuple[int, int, int, int]], size: int) -> np.ndarray:
    """把每個視窗的分數平均回像素 -> (size, size)。"""
    total = np.zeros((size, size), dtype=np.float32)
    count = np.zeros((size, size), dtype=np.float32)
    for sc, (x0, y0, x1, y1) in zip(scores, boxes):
        total[y0:y1, x0:x1] += sc
        count[y0:y1, x0:x1] += 1.0
    return total / np.maximum(count, 1.0)


class CLIPZeroShot(AnomalyModel):
    name = "clip_zeroshot"

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch16",
        pixel_maps: bool = True,
        map_size: int = 448,
        window_scales: Sequence[int] = (2, 3),
        chunk_size: int = 128,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.supports_pixel = pixel_maps
        self.map_size = map_size
        self.window_scales = tuple(window_scales)
        self.chunk_size = chunk_size
        self._text_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.model = None
        self.processor = None

    def is_ready(self) -> bool:
        return self.model is not None and self.processor is not None

    def unload(self) -> None:
        self.model = None
        self.processor = None
        self._text_cache.clear()
        free_memory()

    def load(self) -> None:
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)

    def _encode_text(self, prompts: List[str]) -> np.ndarray:
        import torch
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            pooled = self.model.text_model(**inputs).pooler_output
            return self.model.text_projection(pooled).cpu().numpy()

    def _text_features(self, category: str) -> Tuple[np.ndarray, np.ndarray]:
        if category not in self._text_cache:
            normal, anomaly = build_prompts(category)
            self._text_cache[category] = (self._encode_text(normal), self._encode_text(anomaly))
        return self._text_cache[category]

    def _image_features(self, images: List[Image.Image]) -> np.ndarray:
        """分塊編碼，避免一次放入過多裁切圖。"""
        import torch
        feats = []
        for i in range(0, len(images), self.chunk_size):
            inputs = self.processor(images=images[i:i + self.chunk_size], return_tensors="pt").to(self.device)
            with torch.no_grad():
                pooled = self.model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
                feats.append(self.model.visual_projection(pooled).cpu().numpy())
        return np.concatenate(feats)

    def predict(self, images: List[Image.Image], category: str) -> Prediction:
        normal, anomaly = self._text_features(category)
        if not self.supports_pixel:
            return Prediction(anomaly_probability(self._image_features(images), normal, anomaly), None)

        size = self.map_size
        boxes = window_boxes(size, self.window_scales)
        crops: List[Image.Image] = []
        for im in images:
            resized = im.convert("RGB").resize((size, size), Image.BICUBIC)
            crops.append(resized)                                   # 第 0 個：整張影像
            crops.extend(resized.crop(b) for b in boxes)
        probs = anomaly_probability(self._image_features(crops), normal, anomaly)
        probs = probs.reshape(len(images), 1 + len(boxes))
        maps = np.stack([accumulate_window_scores(p[1:], boxes, size) for p in probs])
        return Prediction(scores=probs[:, 0], maps=maps)

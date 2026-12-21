"""WinCLIP（zero-shot，經 anomalib 的 torch 層 WinClipModel）。

為相容不同 anomalib 版本：建構參數依實際簽名組裝，輸出依型別/維度解析。
"""
import contextlib
import inspect
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .base import AnomalyModel, Prediction
from .utils import clean_category, free_memory, preprocess_images


def build_init_kwargs(cls: Any, class_name: str) -> Dict[str, Any]:
    """只傳入該版本建構子支援的參數（zero-shot：不給 reference images / k_shot）。"""
    params = inspect.signature(cls.__init__).parameters
    kwargs: Dict[str, Any] = {}
    if "class_name" in params:
        kwargs["class_name"] = class_name
    if "k_shot" in params:       # 舊版或某些版本才有
        kwargs["k_shot"] = 0
    return kwargs


LEGACY_CKPT_HINT = (
    "WinCLIP's open_clip weights are a legacy-format checkpoint that torch>=2.6 refuses to load "
    "with weights_only=True. Use WinCLIPModel(allow_legacy_checkpoint=True) (default), or, if you "
    "trust the source, rerun with: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python run_benchmark.py ..."
)


@contextlib.contextmanager
def legacy_torch_load():
    """僅在此區塊內，讓未指定 weights_only 的 torch.load 以 weights_only=False 載入。
    只用於載入 open_clip 官方預訓練權重（舊版 pickle 格式），離開區塊即還原。"""
    import torch
    original = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = original


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def unpack_output(out: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """解析 InferenceBatch / tuple / dict -> (scores (B,), maps (B,H,W) 或 None)。"""
    if hasattr(out, "pred_score"):
        a, b = out.pred_score, getattr(out, "anomaly_map", None)
    elif isinstance(out, dict):
        a, b = out.get("pred_score"), out.get("anomaly_map")
    elif isinstance(out, (tuple, list)):
        a, b = out[0], out[1] if len(out) > 1 else None
    else:
        a, b = out, None
    a = _to_numpy(a) if a is not None else None
    b = _to_numpy(b) if b is not None else None
    if a is not None and b is not None and a.ndim > b.ndim:   # 順序顛倒時交換
        a, b = b, a
    if a is None:
        raise ValueError("WinCLIP output has no image-level score")
    if b is not None and b.ndim == 4:
        b = b[:, 0]
    return a.reshape(-1).astype(np.float32), (b.astype(np.float32) if b is not None else None)


class WinCLIPModel(AnomalyModel):
    name = "winclip"
    supports_pixel = True

    def __init__(self, input_size: int = 240, allow_legacy_checkpoint: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.input_size = input_size
        self.allow_legacy_checkpoint = allow_legacy_checkpoint
        self._net = None
        self._category: Optional[str] = None

    def is_ready(self) -> bool:
        """WinClipModel 依類別惰性建立，首次 predict 後才存在。"""
        return self._net is not None

    def unload(self) -> None:
        self._net = None
        self._category = None
        free_memory()

    def load(self) -> None:
        from anomalib.models.image.winclip.torch_model import WinClipModel
        self._cls = WinClipModel

    def _ensure(self, category: str) -> None:
        if self._category != category:
            self._net = None            # 先釋放舊類別的模型，避免換類別時同時佔用兩份
            self._category = None
            free_memory()
            kwargs = build_init_kwargs(self._cls, clean_category(category))
            guard = legacy_torch_load() if self.allow_legacy_checkpoint else contextlib.nullcontext()
            try:
                with guard:
                    self._net = self._cls(**kwargs).to(self.device).eval()
            except pickle.UnpicklingError as e:
                raise RuntimeError(LEGACY_CKPT_HINT) from e
            self._category = category

    def predict(self, images: List[Image.Image], category: str) -> Prediction:
        import torch
        self._ensure(category)
        x = torch.from_numpy(preprocess_images(images, self.input_size)).to(self.device)
        with torch.no_grad():
            out = self._net(x)
        scores, maps = unpack_output(out)
        return Prediction(scores=scores, maps=maps)

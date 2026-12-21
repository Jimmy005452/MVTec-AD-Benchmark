"""單筆預測視覺化：輸入影像 / Ground truth / 預測異常圖。"""
import os
import random
from typing import List, Optional

import numpy as np
from PIL import Image

from .data import Record


def pick_random_record(records: List[Record], rng: random.Random, only_anomalous: bool = False) -> Record:
    """從 records 隨機挑一筆；only_anomalous=True 時只從異常影像中挑。"""
    pool = [r for r in records if r.is_anomaly] if only_anomalous else list(records)
    if not pool:
        raise ValueError("No anomalous records to sample from." if only_anomalous else "No records to sample from.")
    return pool[rng.randrange(len(pool))]


def normalize_map(amap: np.ndarray) -> np.ndarray:
    """異常圖 min-max 正規化到 [0,1]（每張各自正規化；全為常數時回傳全 0）。"""
    a = np.asarray(amap, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    return np.zeros_like(a) if hi - lo < 1e-12 else (a - lo) / (hi - lo)


def sample_filename(model_name: str, record: Record) -> str:
    stem = os.path.splitext(os.path.basename(record.filepath))[0]
    return f"{model_name}_{record.category}_{record.defect}_{stem}.png"


def render_prediction_figure(
    image: Image.Image,
    gt_mask: Optional[np.ndarray],
    amap: Optional[np.ndarray],
    score: float,
    model_name: str,
    record: Record,
):
    """image / gt_mask / amap 需為同一解析度 (S,S)。回傳 matplotlib Figure。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = np.asarray(image.convert("RGB"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))

    axes[0].imshow(rgb)
    axes[0].set_title("Input")

    axes[1].imshow(rgb)
    if gt_mask is None:
        axes[1].set_title(f"Ground truth: {record.defect} (mask missing)")
    else:
        red = np.zeros((*gt_mask.shape, 4), dtype=np.float32)
        red[gt_mask] = (1.0, 0.0, 0.0, 0.55)
        axes[1].imshow(red)
        axes[1].set_title(f"Ground truth: {record.defect}")

    axes[2].imshow(rgb)
    if amap is None:
        axes[2].set_title(f"{model_name}: no anomaly map (score={score:.4f})")
    else:
        axes[2].imshow(normalize_map(amap), cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
        axes[2].set_title(f"{model_name} (score={score:.4f})")
        axes[2].set_xlabel("heatmap normalized per image", fontsize=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{record.category} | {os.path.basename(record.filepath)}")
    fig.tight_layout()
    return fig


def save_figure(fig, path: str, dpi: int = 150) -> str:
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path

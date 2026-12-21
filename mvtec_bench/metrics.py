"""評估指標：I-AUROC、I-AP、P-AUROC、PRO（純 numpy / sklearn / scipy，方便單元測試）。"""
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

METRIC_KEYS = ("image_auroc", "image_ap", "pixel_auroc", "pro")
CONNECTIVITY_8 = np.ones((3, 3), dtype=int)   # 官方 PRO 以 8-連通定義連通異常區域


def _single_class(y: np.ndarray) -> bool:
    return len(np.unique(y)) < 2


def image_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(labels)
    return float("nan") if _single_class(y) else float(roc_auc_score(y, scores))


def image_ap(labels: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(labels)
    return float("nan") if _single_class(y) else float(average_precision_score(y, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """masks: (N,H,W) bool；maps: (N,H,W) float，皆為同一解析度。"""
    y = np.asarray(masks).reshape(-1).astype(int)
    return float("nan") if _single_class(y) else float(roc_auc_score(y, np.asarray(maps).reshape(-1)))


def pro_score(
    masks: np.ndarray,
    maps: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 1000,
) -> float:
    """Per-Region Overlap：每個連通（8-連通）異常區域的覆蓋率（TPR）對 FPR 的曲線，
    積分到 fpr_limit 並除以 fpr_limit 正規化到 [0,1]（MVTec 官方定義）。"""
    masks = np.asarray(masks).astype(bool)
    maps = np.asarray(maps, dtype=np.float32)
    if not masks.any() or masks.all():
        return float("nan")

    normal_vals = np.sort(maps[~masks])
    region_vals: List[np.ndarray] = []
    for m, a in zip(masks, maps):
        if not m.any():
            continue
        labeled, n = ndimage.label(m, structure=CONNECTIVITY_8)
        region_vals.extend(np.sort(a[labeled == i]) for i in range(1, n + 1))

    # 門檻：整體線性範圍 + 正常像素分位數（讓低 FPR 區間解析度足夠）
    idx = np.linspace(0, normal_vals.size - 1, num_thresholds).astype(int)
    below_min = np.nextafter(maps.min(), np.float32(-np.inf))   # 所有像素皆判為異常 -> (FPR=1, PRO=1)
    thr = np.unique(np.concatenate([[below_min], np.linspace(maps.min(), maps.max(), num_thresholds),
                                    normal_vals[idx]]))

    fpr = 1.0 - np.searchsorted(normal_vals, thr, side="right") / normal_vals.size
    pro = np.mean([1.0 - np.searchsorted(v, thr, side="right") / v.size for v in region_vals], axis=0)

    order = np.lexsort((pro, fpr))      # 先依 FPR、同 FPR 時依 PRO 由小到大
    fpr, pro = fpr[order], pro[order]
    keep = fpr <= fpr_limit
    f, p = fpr[keep], pro[keep]
    if fpr.max() > fpr_limit:                      # 補上 fpr_limit 處的內插點
        f = np.append(f, fpr_limit)
        p = np.append(p, np.interp(fpr_limit, fpr, pro))
    if f.size < 2:
        return float("nan")
    area = np.sum((f[1:] - f[:-1]) * (p[1:] + p[:-1]) / 2.0)
    return float(area / fpr_limit)


def compute_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    masks: Optional[np.ndarray] = None,
    maps: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    out = {
        "image_auroc": image_auroc(labels, scores),
        "image_ap": image_ap(labels, scores),
        "pixel_auroc": float("nan"),
        "pro": float("nan"),
    }
    if masks is not None and maps is not None:
        out["pixel_auroc"] = pixel_auroc(masks, maps)
        out["pro"] = pro_score(masks, maps)
    return out


def aggregate_mean(per_category: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """各指標對類別取平均（忽略 NaN）。"""
    out: Dict[str, float] = {}
    for k in METRIC_KEYS:
        vals = [m[k] for m in per_category.values() if not np.isnan(m.get(k, np.nan))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out

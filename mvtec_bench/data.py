"""資料載入：Voxel51/mvtec-ad (FiftyOne) -> Record 清單。"""
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

NORMAL_LABELS = {"good", "normal", "ok"}


@dataclass
class Record:
    filepath: str
    category: str
    defect: str
    is_anomaly: bool
    mask_path: Optional[str] = None
    mask_array: Optional[np.ndarray] = None


def label_to_str(value: Any) -> str:
    """FiftyOne Classification / 字串 -> 字串；None 視為 good。"""
    if value is None:
        return "good"
    label = getattr(value, "label", None)
    return str(label) if label is not None else str(value)


def is_anomalous(defect: str) -> bool:
    return defect.strip().lower() not in NORMAL_LABELS


def extract_mask_source(value: Any) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """從 fo.Segmentation / 路徑字串取得 (mask_path, mask_array)。"""
    if value is None:
        return None, None
    if isinstance(value, str):
        return value, None
    path = getattr(value, "mask_path", None)
    if path:
        return str(path), None
    arr = getattr(value, "mask", None)
    if arr is not None:
        return None, np.asarray(arr)
    return None, None


def _get(sample: Any, name: str) -> Any:
    try:
        return sample[name]
    except (KeyError, AttributeError):
        return None


def sample_to_record(sample: Any, category_field: str, label_field: str, mask_field: str) -> Record:
    category_value = _get(sample, category_field)
    if category_value is None:
        raise ValueError(
            f"Field '{category_field}' not found; check dataset.get_field_schema() "
            "and pass --category-field."
        )
    defect = label_to_str(_get(sample, label_field))
    mask_path, mask_array = extract_mask_source(_get(sample, mask_field))
    return Record(
        filepath=sample.filepath,
        category=label_to_str(category_value),
        defect=defect,
        is_anomaly=is_anomalous(defect),
        mask_path=mask_path,
        mask_array=mask_array,
    )


def load_fiftyone_dataset(name: str):
    import fiftyone.utils.huggingface as fouh
    return fouh.load_from_hub(name)


def select_split(dataset, split: str):
    """先以 tag 篩選，找不到再用 `split` 欄位。"""
    from fiftyone import ViewField as F
    view = dataset.match_tags(split)
    if len(view) == 0 and dataset.has_field("split"):
        view = dataset.match(F("split") == split)
    if len(view) == 0:
        raise ValueError(f"No samples found for split '{split}'.")
    return view


def validate_fields(dataset, category_field: str, label_field: str) -> None:
    """category / label 欄位不存在時直接報錯（否則 label 缺失會讓所有樣本被當成 good）。"""
    missing = [f for f in (category_field, label_field) if not dataset.has_field(f)]
    if missing:
        raise ValueError(
            f"Field(s) {missing} not found in dataset; check dataset.get_field_schema() "
            "and pass --category-field / --label-field."
        )


def build_records(view, category_field: str, label_field: str, mask_field: str) -> List[Record]:
    return [sample_to_record(s, category_field, label_field, mask_field) for s in view]


def filter_categories(records: List[Record], categories: Optional[List[str]]) -> List[Record]:
    if not categories:
        return records
    wanted = set(categories)
    out = [r for r in records if r.category in wanted]
    if not out:
        raise ValueError(
            f"No records match categories {sorted(wanted)}. "
            f"Available: {sorted({r.category for r in records})}"
        )
    return out


def group_by_category(records: List[Record]) -> Dict[str, List[Record]]:
    groups: Dict[str, List[Record]] = {}
    for r in records:
        groups.setdefault(r.category, []).append(r)
    return dict(sorted(groups.items()))


def limit_per_category(records: List[Record], n: Optional[int], seed: int = 0) -> List[Record]:
    """每個類別最多取 n 筆（固定 seed 隨機抽樣，用於快速試跑）。"""
    if not n:
        return records
    rng = random.Random(seed)
    out: List[Record] = []
    for recs in group_by_category(records).values():
        if len(recs) > n:
            idx = sorted(rng.sample(range(len(recs)), n))
            recs = [recs[i] for i in idx]
        out.extend(recs)
    return out


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """bool mask -> (size, size) bool。縮小時用 BOX（面積平均）後取 > 0，
    只要來源像素有缺陷就保留，避免 NEAREST 讓細長缺陷斷裂或消失而改變 PRO 的區域數。"""
    img = Image.fromarray((np.asarray(mask, dtype=bool) * 255).astype(np.uint8))
    if img.size != (size, size):
        img = img.resize((size, size), Image.BOX)
    return np.asarray(img) > 0


def load_mask(record: Record, size: int) -> Optional[np.ndarray]:
    """回傳 (size, size) bool mask；異常樣本缺 mask 時回傳 None。"""
    if record.mask_path:
        src = np.asarray(Image.open(record.mask_path).convert("L")) > 0
    elif record.mask_array is not None:
        arr = np.asarray(record.mask_array)
        if arr.ndim == 3:
            arr = arr.max(axis=-1)
        src = arr > 0
    elif not record.is_anomaly:
        return np.zeros((size, size), dtype=bool)
    else:
        return None
    return resize_mask(src, size)


def count_missing_masks(records: List[Record]) -> int:
    """異常樣本中沒有 mask 的數量（>0 時像素層級指標會被略過）。"""
    return sum(1 for r in records if r.is_anomaly and r.mask_path is None and r.mask_array is None)

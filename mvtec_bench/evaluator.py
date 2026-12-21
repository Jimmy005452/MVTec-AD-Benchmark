"""評估流程：逐類別推論 -> 指標 -> 彙總。含 tqdm 進度條。"""
import os
import traceback
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from .data import Record, load_image, load_mask
from .metrics import aggregate_mean, compute_metrics
from .models import create_model
from .models.base import AnomalyModel, validate_prediction

Results = Dict[str, Dict[str, Dict[str, float]]]  # model -> category(+"mean") -> metrics


def format_error(e: BaseException) -> str:
    """錯誤訊息附上發生位置（檔名:行號），方便定位。"""
    tb = traceback.extract_tb(e.__traceback__)
    where = f" (at {os.path.basename(tb[-1].filename)}:{tb[-1].lineno})" if tb else ""
    return f"{type(e).__name__}: {e}{where}"


def chunk(seq: Sequence, n: int) -> Iterator[Sequence]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def resize_maps(maps: np.ndarray, size: int) -> np.ndarray:
    """(N,H,W) float -> (N,size,size) float32（雙線性）。"""
    out = [
        np.asarray(Image.fromarray(m.astype(np.float32)).resize((size, size), Image.BILINEAR))
        for m in maps
    ]
    return np.stack(out).astype(np.float32)


def collect_predictions(
    model: AnomalyModel,
    records: List[Record],
    category: str,
    batch_size: int,
    eval_size: int,
    bar: Optional[tqdm] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    scores: List[np.ndarray] = []
    maps: List[np.ndarray] = []
    has_maps = True
    for batch in chunk(records, batch_size):
        pred = model.predict([load_image(r.filepath) for r in batch], category)
        validate_prediction(pred, len(batch))
        scores.append(np.asarray(pred.scores, dtype=np.float32).reshape(-1))
        if pred.maps is None:
            has_maps = False
        elif has_maps:
            maps.append(resize_maps(np.asarray(pred.maps), eval_size))
        if bar is not None:
            bar.update(len(batch))
    return np.concatenate(scores), (np.concatenate(maps) if has_maps and maps else None)


def build_masks(records: List[Record], eval_size: int) -> Optional[np.ndarray]:
    masks = [load_mask(r, eval_size) for r in records]
    return None if any(m is None for m in masks) else np.stack(masks)


def evaluate_category(
    model: AnomalyModel,
    records: List[Record],
    category: str,
    batch_size: int,
    eval_size: int,
    bar: Optional[tqdm] = None,
    notes: Optional[set] = None,
) -> Dict[str, float]:
    notes = notes if notes is not None else set()
    scores, maps = collect_predictions(model, records, category, batch_size, eval_size, bar)
    labels = np.array([int(r.is_anomaly) for r in records])
    if len(set(labels.tolist())) < 2:
        notes.add(f"{category}: sample has only one class (normal or anomalous) -> AUROC is NaN; "
                  "increase --max-per-category")
    masks = None
    if maps is None:
        notes.add("model outputs no anomaly map -> P-AUROC not computed")
    else:
        masks = build_masks(records, eval_size)
        if masks is None:
            notes.add(f"{category}: anomalous images without mask -> P-AUROC skipped "
                      "(check --mask-field)")
    return compute_metrics(labels, scores, masks, maps)


def evaluate_model(
    model: AnomalyModel,
    records_by_category: Dict[str, List[Record]],
    batch_size: int,
    eval_size: int,
) -> Dict[str, Dict[str, float]]:
    per_cat: Dict[str, Dict[str, float]] = {}
    notes: set = set()
    total = sum(len(v) for v in records_by_category.values())
    with tqdm(total=total, desc=f"[{model.name}] images", unit="img") as bar:
        for cat, recs in records_by_category.items():
            bar.set_postfix_str(cat)
            per_cat[cat] = evaluate_category(model, recs, cat, batch_size, eval_size, bar, notes)
    for n in sorted(notes):
        tqdm.write(f"[{model.name}] NOTE: {n}")
    per_cat["mean"] = aggregate_mean(per_cat)
    return per_cat


def run_benchmark(
    model_names: List[str],
    records_by_category: Dict[str, List[Record]],
    batch_size: int,
    eval_size: int,
    device: str,
    factory: Optional[Callable[..., AnomalyModel]] = None,
) -> Tuple[Results, Dict[str, str]]:
    """逐一評估模型；單一模型失敗不會中斷其他模型。回傳 (results, errors)。"""
    factory = factory or create_model  # 於呼叫時才取用，方便測試 patch
    results: Results = {}
    errors: Dict[str, str] = {}
    for name in tqdm(model_names, desc="Models", unit="model"):
        model = None
        try:
            model = factory(name, device=device)
            model.load()
            results[name] = evaluate_model(model, records_by_category, batch_size, eval_size)
        except Exception as e:  # noqa: BLE001
            errors[name] = format_error(e)
        finally:                      # 成功或失敗都釋放，避免多模型連跑時記憶體累積
            if model is not None:
                try:
                    model.unload()
                except Exception:     # noqa: BLE001
                    pass
    return results, errors

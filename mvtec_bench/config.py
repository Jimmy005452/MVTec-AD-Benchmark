"""CLI 參數與設定。"""
import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass
class BenchConfig:
    models: List[str] = field(default_factory=lambda: ["clip_zeroshot"])
    dataset: str = "Voxel51/mvtec-ad"
    split: str = "test"
    categories: Optional[List[str]] = None
    max_per_category: Optional[int] = None
    batch_size: int = 16
    device: str = "auto"
    eval_size: int = 256
    output_dir: str = "results"
    category_field: str = "category"
    label_field: str = "defect"
    mask_field: str = "defect_mask"
    seed: int = 0
    list_models: bool = False


def default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MVTec-AD anomaly detection benchmark (inference only)")
    p.add_argument("--models", nargs="+", default=["clip_zeroshot"])
    p.add_argument("--dataset", default="Voxel51/mvtec-ad")
    p.add_argument("--split", default="test")
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--max-per-category", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--category-field", default="category")
    p.add_argument("--label-field", default="defect")
    p.add_argument("--mask-field", default="defect_mask")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list-models", action="store_true")
    return p


def parse_args(argv: Optional[Sequence[str]] = None) -> BenchConfig:
    parser = build_parser()
    ns = parser.parse_args(argv)
    if not ns.list_models:                       # 在載入資料集前先檢查模型名稱
        from .models import list_models
        unknown = [m for m in ns.models if m not in list_models()]
        if unknown:
            parser.error(f"unknown model(s) {unknown}; available: {list_models()}")
    cfg = BenchConfig(**vars(ns))
    if cfg.device == "auto":
        cfg.device = default_device()
    return cfg

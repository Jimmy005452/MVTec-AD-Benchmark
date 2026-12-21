"""隨機挑一筆資料，用指定模型預測，並把 輸入 / Ground truth / 預測異常圖 存成圖片。

python predict_sample.py --models clip_zeroshot winclip --only-anomalous --sample-seed 42
（其餘參數同 run_benchmark.py，例如 --categories、--split、--device、--eval-size、--output-dir）
"""
import argparse
import os
import random
import sys
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from mvtec_bench.config import parse_args
from mvtec_bench.data import load_image, load_mask
from mvtec_bench.evaluator import format_error, resize_maps
from mvtec_bench.models import create_model
from mvtec_bench.models.base import validate_prediction
from mvtec_bench.visualize import pick_random_record, render_prediction_figure, sample_filename, save_figure
from run_benchmark import prepare_data


def predict_one(name: str, image: Image.Image, category: str, device: str, size: int) -> Tuple[float, Optional[np.ndarray]]:
    """載入模型、預測單張影像，回傳 (影像分數, (size,size) 異常圖或 None)。"""
    model = create_model(name, device=device)
    try:
        model.load()
        pred = model.predict([image], category)
        validate_prediction(pred, 1)
        amap = resize_maps(np.asarray(pred.maps), size)[0] if pred.maps is not None else None
        return float(pred.scores[0]), amap
    finally:
        model.unload()


def main(argv=None) -> int:
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--only-anomalous", action="store_true")
    extra.add_argument("--sample-seed", type=int, default=None)   # 未指定則每次隨機
    extra_ns, rest = extra.parse_known_args(argv)
    cfg = parse_args(rest)

    records = [r for recs in prepare_data(cfg).values() for r in recs]
    seed = extra_ns.sample_seed if extra_ns.sample_seed is not None else random.randrange(2**31)
    record = pick_random_record(records, random.Random(seed), extra_ns.only_anomalous)
    print(f"Sample: {record.category}/{record.defect} {record.filepath} (--sample-seed {seed})")

    size = cfg.eval_size
    image = load_image(record.filepath).resize((size, size), Image.BILINEAR)
    gt_mask = load_mask(record, size)

    saved = 0
    for name in cfg.models:
        try:
            score, amap = predict_one(name, image, record.category, cfg.device, size)
            fig = render_prediction_figure(image, gt_mask, amap, score, name, record)
            path = save_figure(fig, os.path.join(cfg.output_dir, "samples", sample_filename(name, record)))
            print(f"[{name}] score={score:.4f} -> {path}")
            saved += 1
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {format_error(e)}")
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())

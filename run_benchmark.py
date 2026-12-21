"""入口：python run_benchmark.py --models clip_zeroshot winclip"""
import sys

from mvtec_bench.config import BenchConfig, parse_args
from mvtec_bench.data import (build_records, count_missing_masks, filter_categories, group_by_category,
                              limit_per_category, load_fiftyone_dataset, select_split, validate_fields)
from mvtec_bench.evaluator import run_benchmark
from mvtec_bench.models import list_models
from mvtec_bench.report import build_report, save_report


def prepare_data(cfg: BenchConfig):
    dataset = load_fiftyone_dataset(cfg.dataset)
    validate_fields(dataset, cfg.category_field, cfg.label_field)
    view = select_split(dataset, cfg.split)
    records = build_records(view, cfg.category_field, cfg.label_field, cfg.mask_field)
    records = filter_categories(records, cfg.categories)
    records = limit_per_category(records, cfg.max_per_category, cfg.seed)
    return group_by_category(records)


def main(argv=None) -> int:
    cfg = parse_args(argv)
    if cfg.list_models:
        print("\n".join(list_models()))
        return 0
    data = prepare_data(cfg)
    all_records = [r for v in data.values() for r in v]
    missing = count_missing_masks(all_records)
    if missing:
        print(f"WARNING: {missing} anomalous images have no mask (field '{cfg.mask_field}'); "
              "P-AUROC will be skipped. Check the dataset field names with dataset.get_field_schema().")
    results, errors = run_benchmark(cfg.models, data, cfg.batch_size, cfg.eval_size, cfg.device)
    meta = {"Dataset": cfg.dataset, "Split": cfg.split, "Device": cfg.device,
            "Categories": len(data), "Images": len(all_records),
            "Anomalous without mask": missing}
    text = build_report(results, errors, meta)
    print("\n" + text)
    print(f"Saved to: {save_report(text, cfg.output_dir)}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())

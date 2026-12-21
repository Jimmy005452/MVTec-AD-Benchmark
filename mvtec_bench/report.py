"""結果格式化、顯示與儲存 (txt)。"""
import math
import os
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from .metrics import METRIC_KEYS

HEADERS = {
    "image_auroc": "I-AUROC",
    "image_ap": "I-AP",
    "pixel_auroc": "P-AUROC",
    "pro": "PRO",
}
ORDER = ("image_auroc", "image_ap", "pixel_auroc", "pro")


def fmt_value(v: Optional[float]) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.2f}"


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    def row(cells):
        return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"
    return "\n".join([line, row(headers), line, *[row(r) for r in rows], line])


def summary_table(results: Dict[str, Dict[str, Dict[str, float]]]) -> str:
    rows = [[m, *[fmt_value(cats["mean"][k]) for k in ORDER]] for m, cats in results.items()]
    return format_table(["Model", *[HEADERS[k] for k in ORDER]], rows)


def per_category_table(cats: Dict[str, Dict[str, float]]) -> str:
    rows = [[c, *[fmt_value(m[k]) for k in ORDER]] for c, m in cats.items()]
    return format_table(["Category", *[HEADERS[k] for k in ORDER]], rows)


def build_report(
    results: Dict[str, Dict[str, Dict[str, float]]],
    errors: Dict[str, str],
    meta: Optional[Dict[str, object]] = None,
) -> str:
    parts: List[str] = ["MVTec-AD Benchmark Report", f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}"]
    for k, v in (meta or {}).items():
        parts.append(f"{k}: {v}")
    if results:
        parts += ["", "== Summary (mean over categories, %) ==", summary_table(results)]
        for m, cats in results.items():
            parts += ["", f"== {m} (per category, %) ==", per_category_table(cats)]
    if errors:
        parts += ["", "== Failed models =="] + [f"- {m}: {e}" for m, e in errors.items()]
    return "\n".join(parts) + "\n"


def save_report(text: str, output_dir: str, prefix: str = "benchmark") -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path

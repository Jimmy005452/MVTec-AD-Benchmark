"""資料集可正常載入，且結構符合預期（實際載入 Voxel51/mvtec-ad，需網路）。"""
import os

import pytest

from mvtec_bench.config import BenchConfig
from mvtec_bench.data import (build_records, count_missing_masks, group_by_category,
                              load_fiftyone_dataset, select_split)

CFG = BenchConfig()


@pytest.fixture(scope="module")
def dataset():
    return load_fiftyone_dataset(CFG.dataset)


@pytest.fixture(scope="module")
def test_records(dataset):
    view = select_split(dataset, CFG.split)
    return build_records(view, CFG.category_field, CFG.label_field, CFG.mask_field)


def test_dataset_loads(dataset):
    assert len(dataset) > 0


def test_dataset_schema_has_expected_fields(dataset):
    schema = dataset.get_field_schema()
    for name in ("filepath", CFG.category_field, CFG.label_field, "split", CFG.mask_field):
        assert name in schema, f"missing field: {name}"


def test_test_split_has_15_categories(test_records):
    assert len(group_by_category(test_records)) == 15


def test_every_category_has_normal_and_anomalous_images(test_records):
    for cat, recs in group_by_category(test_records).items():
        assert any(r.is_anomaly for r in recs), f"{cat}: no anomalous images"
        assert any(not r.is_anomaly for r in recs), f"{cat}: no normal images"


def test_image_files_exist(test_records):
    assert all(os.path.exists(r.filepath) for r in test_records[:50])


def test_anomalous_images_have_masks(test_records):
    assert count_missing_masks(test_records) == 0

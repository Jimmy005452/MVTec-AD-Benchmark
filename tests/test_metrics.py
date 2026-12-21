"""評估指標計算是否正確（皆以可手算的已知答案驗證）。"""
import numpy as np

from mvtec_bench.metrics import (METRIC_KEYS, aggregate_mean, compute_metrics, image_ap,
                                 image_auroc, pixel_auroc, pro_score)

LABELS = [0, 0, 1, 1]
SCORES = [0.1, 0.4, 0.35, 0.8]


def test_image_auroc_known_value():
    assert np.isclose(image_auroc(LABELS, SCORES), 0.75)


def test_image_auroc_perfect_and_inverted():
    assert image_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert image_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_image_ap_known_value():
    assert np.isclose(image_ap(LABELS, SCORES), 5 / 6)


def test_single_class_is_nan():
    assert np.isnan(image_auroc([0, 0], [0.1, 0.2]))
    assert np.isnan(image_ap([1, 1], [0.1, 0.2]))


def test_pixel_auroc_known_value():
    masks = np.array([[[0, 0], [1, 1]]], dtype=bool)
    maps = np.array([[[0.1, 0.4], [0.35, 0.8]]])
    assert np.isclose(pixel_auroc(masks, maps), 0.75)


def _square_case():
    masks = np.zeros((2, 16, 16), dtype=bool)
    masks[1, 4:8, 4:8] = True
    return masks


def test_pro_perfect_map_is_one():
    masks = _square_case()
    assert pro_score(masks, masks.astype(np.float32)) > 0.99


def test_pro_inverted_map_is_near_zero():
    masks = _square_case()
    assert pro_score(masks, 1.0 - masks.astype(np.float32)) < 0.1


def test_pro_uninformative_map_is_low():
    masks = _square_case()
    assert pro_score(masks, np.zeros(masks.shape, dtype=np.float32)) < 0.25


def test_pro_weights_regions_equally():
    """小區域完全偵測到、大區域完全沒偵測到：PRO 約 0.5～0.7（每個區域等權重），
    與像素數量加權的結果不同。"""
    masks = np.zeros((1, 32, 32), dtype=bool)
    masks[0, 2:4, 2:4] = True          # 小區域 4 px
    masks[0, 16:30, 16:30] = True      # 大區域 196 px
    maps = np.zeros(masks.shape, dtype=np.float32)
    maps[0, 2:4, 2:4] = 1.0
    assert 0.45 < pro_score(masks, maps) < 0.7


def test_pro_diagonal_touching_blobs_are_one_region():
    """斜角相連視為同一區域（8-連通）：大塊偵測到、1 px 小塊沒偵測到，
    若誤用 4-連通會拆成兩個區域而得到約 0.5。"""
    masks = np.zeros((1, 16, 16), dtype=bool)
    masks[0, 4:8, 4:8] = True          # 16 px
    masks[0, 8, 8] = True              # 1 px，僅以對角線與上一塊相連
    maps = np.zeros(masks.shape, dtype=np.float32)
    maps[0, 4:8, 4:8] = 1.0
    assert pro_score(masks, maps) > 0.8


def test_pro_nan_without_anomaly():
    masks = np.zeros((2, 8, 8), dtype=bool)
    assert np.isnan(pro_score(masks, np.random.rand(2, 8, 8)))


def test_compute_metrics_keys_and_values():
    masks = _square_case()
    m = compute_metrics([0, 1], [0.1, 0.9], masks, masks.astype(np.float32))
    assert set(m) == set(METRIC_KEYS)
    assert m["image_auroc"] == 1.0 and m["pixel_auroc"] == 1.0 and m["pro"] > 0.99


def test_compute_metrics_without_maps_gives_nan_pixel_metrics():
    m = compute_metrics([0, 1], [0.1, 0.9])
    assert np.isnan(m["pixel_auroc"]) and np.isnan(m["pro"])


def test_aggregate_mean_ignores_nan():
    nan = float("nan")
    per = {"a": {"image_auroc": 1.0, "image_ap": 1.0, "pixel_auroc": nan, "pro": nan},
           "b": {"image_auroc": 0.5, "image_ap": 0.5, "pixel_auroc": nan, "pro": nan}}
    agg = aggregate_mean(per)
    assert agg["image_auroc"] == 0.75 and np.isnan(agg["pro"])

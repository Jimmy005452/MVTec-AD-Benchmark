"""所有已註冊模型：能載入、能推論、輸出符合預期（實際載入真實模型，需網路與權重）。"""
import numpy as np
import pytest
from PIL import Image

from mvtec_bench.config import default_device
from mvtec_bench.models import create_model, list_models
from mvtec_bench.models.base import Prediction, validate_prediction


def make_images(n=3, size=256, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)) for _ in range(n)]


@pytest.fixture(scope="module", params=list_models())
def model(request):
    m = create_model(request.param, device=default_device())
    m.load()          # 載入失敗會讓本模組所有該模型的測試失敗
    return m


def test_model_loads(model):
    assert model.name in list_models()
    # WinCLIP / AnoDe 的權重為惰性載入（依類別），故先推論一次再確認權重確實已載入
    model.predict(make_images(1), "bottle")
    assert model.is_ready()


def test_model_infers(model):
    pred = model.predict(make_images(), "bottle")
    assert isinstance(pred, Prediction)


def test_inference_output_matches_expectations(model):
    images = make_images(3)
    pred = model.predict(images, "bottle")
    validate_prediction(pred, len(images))                 # scores (B,)、有限值；maps (B,H,W)
    assert np.asarray(pred.scores).dtype.kind == "f"
    assert (np.asarray(pred.scores) >= 0).all()            # 機率或距離，皆不應為負
    if model.supports_pixel:
        assert pred.maps is not None and pred.maps.shape[1] == pred.maps.shape[2] > 1
    else:
        assert pred.maps is None
    # 換類別後仍可正常推論（例如 WinCLIP 會依類別重建 prompt）
    validate_prediction(model.predict(images[:2], "metal_nut"), 2)

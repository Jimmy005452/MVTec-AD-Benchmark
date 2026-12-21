"""AnoDe PatchCore bundle（Hugging Face: peanut2butter9/anode-models）。

bundle 內每個類別一個 `models/patchcore/<category>.pt`：
    {"layers": ("layer2", "layer3"), "reweight_neighbors": 9, "bank": Tensor[M, 1536] (fp16)}
bank 只含 memory bank，特徵萃取與評分流程於此依標準 PatchCore 實作：
    WideResNet-50 (ImageNet) layer2+layer3 -> 3x3 平均池化 -> layer3 雙線性上採樣後串接 (512+1024=1536)
    -> 與 bank 做最近鄰 (L2) -> 取最大 patch 分數並以 k 近鄰 re-weighting -> 影像分數
輸入 256x256（19251 = 188 張訓練圖 x 32x32 patch x 10% coreset 與此一致）。
授權：bundle 為 CC BY-NC-SA 4.0，僅限非商業使用。
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from .base import AnomalyModel, Prediction
from .utils import IMAGENET_MEAN, IMAGENET_STD, free_memory, preprocess_images

REPO_ID = "peanut2butter9/anode-models"
REVISION = "3a1688a96c1f93f5025f1789a3f986d7d76ab58d"   # 固定版本，避免 bundle 更新造成結果變動
SMOOTH_SIGMA = 4.0


def build_embedding(features: Dict[str, torch.Tensor], layers: Sequence[str]) -> torch.Tensor:
    """各層 3x3 平均池化，後面的層上採樣到第一層大小後沿 channel 串接 -> (B, C, H, W)。"""
    pooled = {l: F.avg_pool2d(features[l], kernel_size=3, stride=1, padding=1) for l in layers}
    emb = pooled[layers[0]]
    for l in layers[1:]:
        up = F.interpolate(pooled[l], size=emb.shape[-2:], mode="bilinear", align_corners=False)
        emb = torch.cat([emb, up], dim=1)
    return emb


def nearest_neighbor(queries: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
    """每個 query 到 bank 的最近距離與索引（分塊避免佔用過多記憶體）。"""
    dists, idxs = [], []
    for q in queries.split(chunk):
        d, i = torch.cdist(q, bank).min(dim=1)
        dists.append(d)
        idxs.append(i)
    return torch.cat(dists), torch.cat(idxs)


def score_patches(embedding: torch.Tensor, bank: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """回傳 (影像分數 (B,), patch 分數 (B,H,W))。k>1 時套用 PatchCore re-weighting。"""
    b, c, h, w = embedding.shape
    flat = embedding.permute(0, 2, 3, 1).reshape(b * h * w, c)
    dist, idx = nearest_neighbor(flat, bank)
    patch_scores = dist.reshape(b, h * w)
    nn_index = idx.reshape(b, h * w)
    if k <= 1:
        return patch_scores.amax(dim=1), patch_scores.reshape(b, h, w)

    ar = torch.arange(b, device=embedding.device)
    max_patch = patch_scores.argmax(dim=1)
    s_star = patch_scores[ar, max_patch]
    feat_star = flat.reshape(b, h * w, c)[ar, max_patch]            # (B, C)
    nn_sample = bank[nn_index[ar, max_patch]]                       # (B, C)
    k_eff = min(k, bank.shape[0])
    support = torch.cdist(nn_sample, bank).topk(k_eff, dim=1, largest=False).indices   # (B, k)
    d_support = torch.linalg.vector_norm(feat_star.unsqueeze(1) - bank[support], dim=-1)  # (B, k)
    weights = 1.0 - torch.softmax(d_support, dim=1)[:, 0]
    return weights * s_star, patch_scores.reshape(b, h, w)


def smooth_anomaly_map(patch_scores: np.ndarray, out_size: int, sigma: float = SMOOTH_SIGMA) -> np.ndarray:
    """(B,h,w) patch 分數 -> 雙線性放大到 out_size 並做高斯平滑 -> (B,out,out)。"""
    t = torch.from_numpy(patch_scores).unsqueeze(1).float()
    up = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)[:, 0].numpy()
    return np.stack([gaussian_filter(m, sigma=sigma) for m in up]).astype(np.float32)


class AnoDePatchCore(AnomalyModel):
    name = "anode_patchcore"
    supports_pixel = True

    def __init__(self, input_size: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.input_size = input_size
        self._category = None
        self._bank = None
        self._backbone = None
        self._layers: List[str] = []
        self._k = 1

    def is_ready(self) -> bool:
        """backbone 於 load() 取得；bank 為每類別惰性下載，首次 predict 後才存在。"""
        return self._backbone is not None and self._bank is not None

    def unload(self) -> None:
        self._backbone = None
        self._bank = None
        self._category = None
        free_memory()

    def load(self) -> None:
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self._backbone = net.to(self.device).eval()

    def _ensure(self, category: str) -> None:
        if self._category == category:
            return
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(REPO_ID, f"models/patchcore/{category}.pt", revision=REVISION)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self._layers = list(ckpt["layers"])
        self._k = int(ckpt["reweight_neighbors"])
        self._bank = ckpt["bank"].to(self.device, dtype=torch.float32)
        self._category = category

    def _extract(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = self._backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        feats: Dict[str, torch.Tensor] = {}
        last = max(int(l[-1]) for l in self._layers)
        for i in range(1, last + 1):
            x = getattr(b, f"layer{i}")(x)
            feats[f"layer{i}"] = x
        return feats

    def predict(self, images: List[Image.Image], category: str) -> Prediction:
        self._ensure(category)
        x = torch.from_numpy(preprocess_images(images, self.input_size, IMAGENET_MEAN, IMAGENET_STD)).to(self.device)
        with torch.no_grad():
            emb = build_embedding(self._extract(x), self._layers)
            if emb.shape[1] != self._bank.shape[1]:
                raise ValueError(f"embedding dim {emb.shape[1]} != bank dim {self._bank.shape[1]}")
            scores, patch_scores = score_patches(emb, self._bank, self._k)
        maps = smooth_anomaly_map(patch_scores.cpu().numpy(), self.input_size)
        return Prediction(scores=scores.cpu().numpy().astype(np.float32), maps=maps)

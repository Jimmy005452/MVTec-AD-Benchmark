# MVTec-AD Benchmark

以 `Voxel51/mvtec-ad` 評估多種異常偵測模型（僅推論，不訓練），指標為 I-AUROC、I-AP、P-AUROC、PRO。

## 安裝
```bash
python -m venv .venv && source .venv/bin/activate   # 建立並啟用虛擬環境。
pip install -r requirements.txt                      # 安裝所有依賴套件。
```

## 執行
```bash
python run_benchmark.py --list-models                                # 列出可用模型名稱。
python run_benchmark.py --models clip_zeroshot                       # 以 CLIP Zero-shot 評估完整測試集。
python run_benchmark.py --models clip_zeroshot winclip anode_patchcore # 依序評估多個模型並輸出比較表。
python run_benchmark.py --models clip_zeroshot --max-per-category 10 # 每類別只取 10 張進行快速試跑。
pytest                                                               # 執行單元測試（需網路與 GPU/CPU 可載入模型）。
```

## 輸出
- 終端機顯示進度條與結果表；結果同時存成 `results/benchmark_<時間>.txt`。

## 備註
- anode_patchcore 使用 Hugging Face `peanut2butter9/anode-models` 的 memory bank（以 MVTec 訓練影像建立，非 zero-shot），授權 CC BY-NC-SA 4.0，僅限非商業使用。
- CLIP Zero-shot 的異常圖由多尺度滑動視窗計算（每張約 46 次 CLIP 推論），因此比只算影像分數慢；準確度為簡易基準。
- WinCLIP 需要 `open_clip_torch<2.26.1`（anomalib 的相容範圍），否則會出現 `too many values to unpack`。
- WinCLIP 的 open_clip 權重為舊版 pickle 格式，程式僅在建立該模型時放寬 `torch.load` 的 `weights_only`（需信任 open_clip 官方權重來源）；不想放寬可設 `WinCLIPModel(allow_legacy_checkpoint=False)`。

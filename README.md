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

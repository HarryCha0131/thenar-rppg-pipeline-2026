# RGB+NIR 手部 rPPG 心率估測（展示型精簡）

[English](README.md) | [繁體中文](README-zh-TW.md)

本專案公開 RGB+NIR 手部 rPPG 心率估測的核心流程與評估框架，提供可重現的資料格式說明、模組化演算法與指標計算腳本，並包含示範輸入/輸出格式。

## 專案重點
- 模組化流程：讀取資料 → ROI 追蹤 → rPPG 心率估測 → 評估指標
- 三種方法：RGB-only、NIR-only、RGB+NIR 融合（ICA）
- 輸出標準化：視窗層級 HR 與統計摘要

## 目錄結構
- `src/`：核心模組
- `scripts/`：執行入口
- `data/`：資料（不放大型檔）
- `docs/`：資料格式與指標定義
- `notebooks/`：研究用筆記本
- `legacy/`：歷史腳本（非展示流程）
- `rec/`：本地錄製 session（預設不納入版本控制）
- `huggingface-dataset/`：整理後可公開的非 raw dataset workspace

## 環境需求
- Python 3.11+
- 套件：mediapipe、opencv-python、numpy 等（見 `pyproject.toml`）

## 安裝
```bash
uv venv
source .venv/bin/activate
uv sync
```

## 資料格式
請參考 `docs/data_format-zh-TW.md`。

## 執行方式
### 1) 跑完整流程
```bash
python scripts/run_pipeline.py --session rec/session_YYYYMMDD_HHMMSS --output outputs
```

若不指定 `--session`，會自動抓 `rec/` 下最新 session。

### 2) 計算指標（MAE/RMSE）
```bash
python scripts/run_metrics.py --pred outputs/session_YYYYMMDD_HHMMSS/fusion_metrics.csv --gt data/sample/gt_hr.csv
```

## 輸出格式
- `*_metrics.csv`：視窗層級 HR/品質指標
- `summary.csv`：每個方法的統計摘要

## 指標定義
請參考 `docs/metrics-zh-TW.md`。

## 文件語言
核心文件目前已提供英文與繁體中文版本；每份對應文件的開頭都可以直接切換語言。

## Issue / Discussion
歡迎透過 GitHub Issue 與 Discussion 交流想法或回報問題。

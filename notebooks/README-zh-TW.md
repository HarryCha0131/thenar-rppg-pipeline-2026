# 實驗流程（精簡版）

[English](README.md) | [繁體中文](README-zh-TW.md)

本頁整理展示型的實驗流程，保留關鍵步驟與代表性圖例，方便快速理解與重現。

## 1. 整體流程
核心流程：資料讀取 → ROI 追蹤 → rPPG 訊號萃取 → 頻域估測 → 指標評估。

## 2. ROI 追蹤
以 thenar 區域為主，使用手部 landmark 估 ROI，並做平滑追蹤。

## 3. 時域訊號
先觀察原始訊號，再做 detrend + band-pass，確認週期性是否合理。

## 4. 頻域分析（Welch PSD）
以 Welch PSD 找心率主峰，並比較 RGB vs RGB+NIR。

## 5. ECG 對齊與評估
將 ECG 參考與 rPPG 視窗對齊，計算 MAE/RMSE 等指標。

## 6. 輸出與重現
完整流程請使用 `scripts/run_pipeline.py` 與 `scripts/run_metrics.py`。

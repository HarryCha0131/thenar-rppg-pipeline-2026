# Experiment Workflow (Condensed)

[English](README.md) | [繁體中文](README-zh-TW.md)

This page summarizes the demo-oriented experiment flow and keeps only the key steps and representative analysis angles needed for quick understanding and reproduction.

## 1. End-to-End Flow
Core flow: data loading -> ROI tracking -> rPPG signal extraction -> frequency-domain estimation -> metric evaluation.

## 2. ROI Tracking
The workflow focuses on the thenar region and uses hand landmarks to estimate and smooth the ROI across frames.

## 3. Time-Domain Signals
The signal is first inspected in its raw form and then processed with detrending and band-pass filtering to verify that the periodic component is reasonable.

## 4. Frequency Analysis (Welch PSD)
Welch PSD is used to locate the dominant heart-rate peak and to compare RGB-only results against RGB+NIR fusion.

## 5. ECG Alignment and Evaluation
The ECG reference is aligned with the rPPG windows to compute metrics such as MAE and RMSE.

## 6. Outputs and Reproducibility
Use `scripts/run_pipeline.py` and `scripts/run_metrics.py` for the reproducible demo workflow.

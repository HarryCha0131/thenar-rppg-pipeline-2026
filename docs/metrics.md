# Metric Definitions

[English](metrics.md) | [繁體中文](metrics-zh-TW.md)

This project currently uses the following evaluation metrics.

## MAE (Mean Absolute Error)
\[
\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|
\]

## RMSE (Root Mean Squared Error)
\[
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}
\]

## MAPE (Mean Absolute Percentage Error)
\[
\mathrm{MAPE} = \frac{1}{N}\sum_{i=1}^{N} \left|\frac{y_i - \hat{y}_i}{y_i + \epsilon}\right|
\]

Where:
- $y_i$ is the ground-truth heart rate in bpm
- $\hat{y}_i$ is the estimated heart rate in bpm
- $\epsilon$ is a small constant used to avoid division by zero

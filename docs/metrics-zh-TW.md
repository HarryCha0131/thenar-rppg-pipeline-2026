# 評估指標定義

[English](metrics.md) | [繁體中文](metrics-zh-TW.md)

本專案提供以下指標：

## MAE（Mean Absolute Error）
\[
\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|
\]

## RMSE（Root Mean Squared Error）
\[
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2}
\]

## MAPE（Mean Absolute Percentage Error）
\[
\mathrm{MAPE} = \frac{1}{N}\sum_{i=1}^{N} \left|\frac{y_i - \hat{y}_i}{y_i + \epsilon}\right|
\]

其中：
- $y_i$ 為真值心率（bpm）
- $\hat{y}_i$ 為估測心率（bpm）
- $\epsilon$ 為避免除以 0 的小常數

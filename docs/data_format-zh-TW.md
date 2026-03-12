# 資料格式說明

[English](data_format.md) | [繁體中文](data_format-zh-TW.md)

本專案預期的 session 目錄結構如下：

```text
rec/
  session_YYYYMMDD_HHMMSS/
    meta.json
    timestamps.csv
    rgb/frames/frame_000001.png
    nir/frames/frame_000001.png
```

## meta.json
範例欄位：

```json
{
  "target_fps": 30
}
```

## timestamps.csv
必要欄位：
- `frame_idx`：影格序號（對應檔名）
- `t_sec`：時間（秒）

可選欄位：
- `ok_rgb`：RGB 是否可用（1/0）
- `ok_nir`：NIR 是否可用（1/0）

範例：

```text
frame_idx,t_sec,ok_rgb,ok_nir
1,0.033,1,1
2,0.066,1,1
```

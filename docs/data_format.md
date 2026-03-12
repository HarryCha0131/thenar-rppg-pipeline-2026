# Data Format

[English](data_format.md) | [繁體中文](data_format-zh-TW.md)

This project expects each recording session to follow the directory layout below:

```text
rec/
  session_YYYYMMDD_HHMMSS/
    meta.json
    timestamps.csv
    rgb/frames/frame_000001.png
    nir/frames/frame_000001.png
```

## meta.json
Example field:

```json
{
  "target_fps": 30
}
```

## timestamps.csv
Required columns:
- `frame_idx`: frame index matching the saved frame file name
- `t_sec`: elapsed time in seconds

Optional columns:
- `ok_rgb`: whether the RGB frame is available (`1` or `0`)
- `ok_nir`: whether the NIR frame is available (`1` or `0`)

Example:

```text
frame_idx,t_sec,ok_rgb,ok_nir
1,0.033,1,1
2,0.066,1,1
```

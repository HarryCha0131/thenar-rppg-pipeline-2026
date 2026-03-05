from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import csv
import json

import cv2
import numpy as np


@dataclass
class FrameRecord:
    frame_idx: int
    t_sec: float
    ok_rgb: bool
    ok_nir: bool
    rgb: np.ndarray | None
    nir: np.ndarray | None


@dataclass
class SessionMeta:
    target_fps: float


class SessionLoader:
    def __init__(self, session_dir: str | Path) -> None:
        self.session_dir = Path(session_dir)
        self.meta_path = self.session_dir / "meta.json"
        self.ts_path = self.session_dir / "timestamps.csv"
        self.rgb_frames_dir = self.session_dir / "rgb" / "frames"
        self.nir_frames_dir = self.session_dir / "nir" / "frames"

        self._validate_paths()
        self.meta = self._load_meta()
        self.rows = self._load_rows()

    def _validate_paths(self) -> None:
        if not self.meta_path.exists():
            raise FileNotFoundError(f"meta.json not found: {self.meta_path}")
        if not self.ts_path.exists():
            raise FileNotFoundError(f"timestamps.csv not found: {self.ts_path}")
        if not self.rgb_frames_dir.exists():
            raise FileNotFoundError(f"rgb frames dir not found: {self.rgb_frames_dir}")
        if not self.nir_frames_dir.exists():
            raise FileNotFoundError(f"nir frames dir not found: {self.nir_frames_dir}")

    def _load_meta(self) -> SessionMeta:
        meta_raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
        target_fps = float(meta_raw.get("target_fps", 30))
        return SessionMeta(target_fps=target_fps)

    def _load_rows(self) -> list[tuple[int, float, bool, bool]]:
        rows: list[tuple[int, float, bool, bool]] = []
        with open(self.ts_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                frame_idx = int(row["frame_idx"])
                t_sec = float(row["t_sec"])
                ok_rgb = bool(int(row.get("ok_rgb", "1")))
                ok_nir = bool(int(row.get("ok_nir", "1")))
                rows.append((frame_idx, t_sec, ok_rgb, ok_nir))
        return rows

    def iter_frames(
        self, read_unchanged: bool = True, require_both: bool = False
    ) -> Iterator[FrameRecord]:
        flag = cv2.IMREAD_UNCHANGED if read_unchanged else cv2.IMREAD_COLOR
        for frame_idx, t_sec, ok_rgb, ok_nir in self.rows:
            rgb_path = self.rgb_frames_dir / f"frame_{frame_idx:06d}.png"
            nir_path = self.nir_frames_dir / f"frame_{frame_idx:06d}.png"

            rgb = None
            nir = None

            if ok_rgb and rgb_path.exists():
                rgb = cv2.imread(str(rgb_path), flag)
                # 若讀到灰階，轉成 BGR 以統一處理
                if rgb is not None and rgb.ndim == 2:
                    rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)

            if ok_nir and nir_path.exists():
                nir = cv2.imread(str(nir_path), flag)
                # NIR 可能是灰階或 BGR，保持原樣

            if require_both and (rgb is None or nir is None):
                continue

            yield FrameRecord(
                frame_idx=frame_idx,
                t_sec=t_sec,
                ok_rgb=ok_rgb,
                ok_nir=ok_nir,
                rgb=rgb,
                nir=nir,
            )


def find_latest_session(rec_dir: str | Path) -> Path:
    rec_dir = Path(rec_dir)
    sessions = sorted(
        [p for p in rec_dir.iterdir() if p.is_dir() and p.name.startswith("session_")]
    )
    if not sessions:
        raise FileNotFoundError(f"No sessions found under {rec_dir}")
    return sessions[-1]

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import csv
import numpy as np
import mediapipe as mp

from src.io.session import SessionLoader
from src.metrics.metrics import estimate_hr_from_multichannel, estimate_hr_from_signal
from src.rppg.roi import ThenarRoiTracker, landmarks_to_points


@dataclass
class RppgSample:
    t_sec: float
    rgb_mean: np.ndarray | None
    nir_mean: float | None
    valid_rgb: bool
    valid_nir: bool


@dataclass
class PipelineConfig:
    model_path: str = "models/hand_landmarker.task"
    window_sec: float = 10.0
    window_overlap: float = 0.5
    bandpass_low_hz: float = 0.7
    bandpass_high_hz: float = 4.0
    snr_delta_hz: float = 0.15
    hr_jump_bpm: float = 8.0


class RppgPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def run(
        self, session_dir: str | Path, output_dir: str | Path, methods: list[str]
    ) -> dict[str, list[dict]]:
        session_dir = Path(session_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        loader = SessionLoader(session_dir)
        tracker = ThenarRoiTracker()

        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        samples: list[RppgSample] = []
        results: dict[str, list[dict]] = {"rgb": [], "nir": [], "fusion": []}
        last_hr: dict[str, float | None] = {"fusion": None}

        window_start = None
        window_step = self.config.window_sec * (1.0 - self.config.window_overlap)

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            for record in loader.iter_frames():
                rgb = record.rgb
                nir = record.nir

                roi = None
                if rgb is not None:
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=rgb[:, :, ::-1]
                    )
                    res = landmarker.detect_for_video(
                        mp_image, int(record.t_sec * 1000)
                    )
                    if res.hand_landmarks:
                        points = landmarks_to_points(res.hand_landmarks[0], rgb.shape)
                        roi = tracker.update(points)
                roi_result = tracker.extract_means(rgb, nir, roi)

                samples.append(
                    RppgSample(
                        t_sec=record.t_sec,
                        rgb_mean=roi_result.rgb_mean,
                        nir_mean=roi_result.nir_mean,
                        valid_rgb=roi_result.valid_rgb,
                        valid_nir=roi_result.valid_nir,
                    )
                )

                if window_start is None:
                    window_start = record.t_sec

                while record.t_sec >= window_start + self.config.window_sec:
                    window_end = window_start + self.config.window_sec
                    window_samples = [
                        s for s in samples if window_start <= s.t_sec < window_end
                    ]
                    total = len(window_samples)

                    if "rgb" in methods:
                        rgb_valid = [
                            s
                            for s in window_samples
                            if s.valid_rgb and s.rgb_mean is not None
                        ]
                        rgb_metrics = self._init_metrics(
                            window_start, window_end, rgb_valid, total
                        )
                        if len(rgb_valid) >= 6:
                            t_valid = np.array(
                                [s.t_sec for s in rgb_valid], dtype=np.float64
                            )
                            g_valid = np.array(
                                [s.rgb_mean[1] for s in rgb_valid], dtype=np.float64
                            )
                            peak = estimate_hr_from_signal(
                                t_valid,
                                g_valid,
                                self.config.bandpass_low_hz,
                                self.config.bandpass_high_hz,
                                self.config.snr_delta_hz,
                            )
                            rgb_metrics.update(peak)
                        results["rgb"].append(rgb_metrics)

                    if "nir" in methods:
                        nir_valid = [
                            s
                            for s in window_samples
                            if s.valid_nir and s.nir_mean is not None
                        ]
                        nir_metrics = self._init_metrics(
                            window_start, window_end, nir_valid, total
                        )
                        if len(nir_valid) >= 6:
                            t_valid = np.array(
                                [s.t_sec for s in nir_valid], dtype=np.float64
                            )
                            x_valid = np.array(
                                [s.nir_mean for s in nir_valid], dtype=np.float64
                            )
                            peak = estimate_hr_from_signal(
                                t_valid,
                                x_valid,
                                self.config.bandpass_low_hz,
                                self.config.bandpass_high_hz,
                                self.config.snr_delta_hz,
                            )
                            nir_metrics.update(peak)
                        results["nir"].append(nir_metrics)

                    if "fusion" in methods:
                        fusion_valid = [
                            s
                            for s in window_samples
                            if s.valid_rgb
                            and s.rgb_mean is not None
                            and s.valid_nir
                            and s.nir_mean is not None
                        ]
                        fusion_metrics = self._init_metrics(
                            window_start, window_end, fusion_valid, total
                        )
                        if len(fusion_valid) >= 8:
                            t_valid = np.array(
                                [s.t_sec for s in fusion_valid], dtype=np.float64
                            )
                            X_valid = np.array(
                                [
                                    np.concatenate([s.rgb_mean, [s.nir_mean]])
                                    for s in fusion_valid
                                ],
                                dtype=np.float32,
                            )
                            peak = estimate_hr_from_multichannel(
                                t_valid,
                                X_valid,
                                self.config.bandpass_low_hz,
                                self.config.bandpass_high_hz,
                                self.config.snr_delta_hz,
                                last_hr.get("fusion"),
                                self.config.hr_jump_bpm,
                            )
                            fusion_metrics.update(peak)
                            hr_val = fusion_metrics.get("hr_bpm", float("nan"))
                            if np.isfinite(hr_val):
                                last_hr["fusion"] = hr_val
                        results["fusion"].append(fusion_metrics)

                    window_start += window_step
                    samples = [s for s in samples if s.t_sec >= window_start]

        self._write_results(output_dir, results, methods)
        return results

    def _init_metrics(
        self,
        window_start: float,
        window_end: float,
        valid_samples: list[RppgSample],
        total: int,
    ) -> dict:
        valid_ratio = float(len(valid_samples) / total) if total > 0 else 0.0
        return {
            "window_start": window_start,
            "window_end": window_end,
            "valid_ratio": valid_ratio,
            "n_valid": len(valid_samples),
            "n_total": total,
            "fs_est": float("nan"),
            "f_peak_hz": float("nan"),
            "hr_bpm": float("nan"),
            "prom": float("nan"),
            "snr_db": float("nan"),
            "spr": float("nan"),
            "fwhm_hz": float("nan"),
            "component_idx": float("nan"),
            "component_score": float("nan"),
            "harmonic_halved": 0,
            "continuity_ok": 1,
            "f_candidate_hz": float("nan"),
            "hr_candidate_bpm": float("nan"),
            "reject_reason": "",
        }

    def _summary_stats(self, values: list[float]) -> tuple[float, float]:
        if not values:
            return float("nan"), float("nan")
        arr = np.array(values, dtype=np.float64)
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        return med, float(q75 - q25)

    def _write_results(
        self, output_dir: Path, results: dict[str, list[dict]], methods: list[str]
    ) -> None:
        fieldnames = [
            "window_start",
            "window_end",
            "valid_ratio",
            "n_valid",
            "n_total",
            "fs_est",
            "f_peak_hz",
            "hr_bpm",
            "prom",
            "snr_db",
            "spr",
            "fwhm_hz",
            "component_idx",
            "component_score",
            "harmonic_halved",
            "continuity_ok",
            "f_candidate_hz",
            "hr_candidate_bpm",
            "reject_reason",
        ]

        summary_rows = []
        for method in methods:
            rows = results.get(method, [])
            out_path = output_dir / f"{method}_metrics.csv"
            with open(out_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: row.get(k, "") for k in fieldnames})

            hr_series = [
                r["hr_bpm"] for r in rows if np.isfinite(r.get("hr_bpm", float("nan")))
            ]
            prom_series = [
                r["prom"] for r in rows if np.isfinite(r.get("prom", float("nan")))
            ]
            snr_series = [
                r["snr_db"] for r in rows if np.isfinite(r.get("snr_db", float("nan")))
            ]
            spr_series = [
                r["spr"] for r in rows if np.isfinite(r.get("spr", float("nan")))
            ]
            fwhm_series = [
                r["fwhm_hz"]
                for r in rows
                if np.isfinite(r.get("fwhm_hz", float("nan")))
            ]
            valid_series = [
                r["valid_ratio"]
                for r in rows
                if np.isfinite(r.get("valid_ratio", float("nan")))
            ]

            hr_med, hr_iqr = self._summary_stats(hr_series)
            prom_med, prom_iqr = self._summary_stats(prom_series)
            snr_med, snr_iqr = self._summary_stats(snr_series)
            spr_med, spr_iqr = self._summary_stats(spr_series)
            fwhm_med, fwhm_iqr = self._summary_stats(fwhm_series)
            valid_med, valid_iqr = self._summary_stats(valid_series)

            summary_rows.append(
                {
                    "method": method,
                    "windows": len(rows),
                    "hr_median": hr_med,
                    "hr_iqr": hr_iqr,
                    "prom_median": prom_med,
                    "prom_iqr": prom_iqr,
                    "snr_median": snr_med,
                    "snr_iqr": snr_iqr,
                    "spr_median": spr_med,
                    "spr_iqr": spr_iqr,
                    "fwhm_median": fwhm_med,
                    "fwhm_iqr": fwhm_iqr,
                    "valid_ratio_median": valid_med,
                    "valid_ratio_iqr": valid_iqr,
                }
            )

        summary_path = output_dir / "summary.csv"
        summary_fields = [
            "method",
            "windows",
            "hr_median",
            "hr_iqr",
            "prom_median",
            "prom_iqr",
            "snr_median",
            "snr_iqr",
            "spr_median",
            "spr_iqr",
            "fwhm_median",
            "fwhm_iqr",
            "valid_ratio_median",
            "valid_ratio_iqr",
        ]
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=summary_fields)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)

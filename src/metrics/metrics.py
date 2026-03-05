from __future__ import annotations

import numpy as np

from src.rppg.ica import fast_ica, prepare_multichannel, select_bvp_component
from src.rppg.signal import bandpass_fft, peak_metrics_band, welch_psd


def estimate_hr_from_signal(
    t_valid: np.ndarray,
    x_valid: np.ndarray,
    f_low: float,
    f_high: float,
    snr_delta_hz: float,
) -> dict:
    if len(t_valid) < 2:
        return {}

    sort_idx = np.argsort(t_valid)
    t_valid = t_valid[sort_idx]
    x_valid = x_valid[sort_idx]

    dt = np.diff(t_valid)
    dt = dt[dt > 0]
    if len(dt) == 0:
        return {}

    fs = float(1.0 / np.median(dt))
    if fs <= 0:
        return {}

    t_uniform = np.arange(t_valid[0], t_valid[-1], 1.0 / fs)
    if len(t_uniform) < 8:
        return {}

    x_uniform = np.interp(t_uniform, t_valid, x_valid)
    x_mean = float(np.mean(x_uniform))
    if abs(x_mean) < 1e-6:
        return {}

    x = x_uniform / x_mean - 1.0
    x = x - np.mean(x)
    x = bandpass_fft(x, fs, f_low, f_high)

    psd_res = welch_psd(x, fs, nperseg=256)
    if psd_res is None:
        return {}

    freqs, psd = psd_res
    peak = peak_metrics_band(freqs, psd, f_low, f_high, snr_delta_hz)
    if not peak:
        return {}

    peak["fs_est"] = fs
    return peak


def estimate_hr_from_multichannel(
    t_valid: np.ndarray,
    X_valid: np.ndarray,
    f_low: float,
    f_high: float,
    snr_delta_hz: float,
    prev_hr_bpm: float | None,
    hr_jump_max_bpm: float,
) -> dict:
    prep = prepare_multichannel(t_valid, X_valid)
    if prep is None:
        return {"reject_reason": "prep_fail"}
    fs, X_white = prep

    S = fast_ica(X_white)
    if S is None:
        return {"reject_reason": "ica_fail"}

    peak, comp_idx, continuity_ok = select_bvp_component(
        S,
        fs,
        f_low,
        f_high,
        snr_delta_hz,
        prev_hr_bpm,
        hr_jump_max_bpm,
    )
    if not peak:
        return {"reject_reason": "no_peak"}

    peak["fs_est"] = fs
    peak["component_idx"] = comp_idx if comp_idx is not None else float("nan")
    peak["component_score"] = peak.get("score", float("nan"))
    peak["harmonic_halved"] = int(peak.get("harmonic_halved", 0))
    peak["continuity_ok"] = int(continuity_ok)
    peak["f_candidate_hz"] = peak.get("f_peak_hz", float("nan"))
    peak["hr_candidate_bpm"] = peak.get("hr_bpm", float("nan"))
    if not continuity_ok:
        peak["f_peak_hz"] = float("nan")
        peak["hr_bpm"] = float("nan")
        peak["reject_reason"] = "jump"
    return peak

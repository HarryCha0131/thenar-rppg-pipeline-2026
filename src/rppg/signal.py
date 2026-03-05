from __future__ import annotations

import numpy as np


def bandpass_fft(x: np.ndarray, fs: float, f_low: float, f_high: float) -> np.ndarray:
    n = len(x)
    if n < 4:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    X = np.fft.rfft(x)
    mask = (freqs >= f_low) & (freqs <= f_high)
    X[~mask] = 0.0
    return np.fft.irfft(X, n=n)


def welch_psd(
    x: np.ndarray, fs: float, nperseg: int = 256
) -> tuple[np.ndarray, np.ndarray] | None:
    n = len(x)
    if n < 8:
        return None

    nperseg = min(nperseg, n)
    noverlap = nperseg // 2
    step = nperseg - noverlap
    if step <= 0:
        return None

    window = np.hanning(nperseg).astype(np.float32)
    scale = fs * np.sum(window**2)
    if scale <= 0:
        return None

    segments = []
    for start in range(0, n - nperseg + 1, step):
        seg = x[start : start + nperseg]
        seg = seg - np.mean(seg)
        seg = seg * window
        X = np.fft.rfft(seg)
        psd = (np.abs(X) ** 2) / scale
        segments.append(psd)

    if not segments:
        return None

    psd_mean = np.mean(np.stack(segments, axis=0), axis=0)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd_mean


def peak_metrics_band(
    freqs: np.ndarray, psd: np.ndarray, f_low: float, f_high: float, snr_delta_hz: float
) -> dict:
    band_mask = (freqs >= f_low) & (freqs <= f_high)
    if not np.any(band_mask):
        return {}

    f_band = freqs[band_mask]
    p_band = psd[band_mask]
    if len(p_band) == 0:
        return {}

    peak_idx = int(np.argmax(p_band))
    f_peak = float(f_band[peak_idx])
    p_peak = float(p_band[peak_idx])
    p_median = float(np.median(p_band)) if np.all(np.isfinite(p_band)) else float("nan")
    prom = float(p_peak / p_median) if p_median > 0 else float("nan")

    signal_mask = np.abs(f_band - f_peak) <= snr_delta_hz
    signal_power = float(np.sum(p_band[signal_mask]))
    noise_power = float(np.sum(p_band[~signal_mask]))
    snr_db = (
        float(10.0 * np.log10(signal_power / noise_power))
        if noise_power > 0
        else float("nan")
    )

    if len(p_band) > 1:
        sorted_idx = np.argsort(p_band)[::-1]
        second_idx = sorted_idx[1] if len(sorted_idx) > 1 else None
        spr = (
            float(p_band[second_idx] / p_peak)
            if second_idx is not None and p_peak > 0
            else float("nan")
        )
    else:
        spr = float("nan")

    half = p_peak * 0.5
    left = None
    right = None
    for i in range(peak_idx, -1, -1):
        if p_band[i] <= half:
            left = i
            break
    for i in range(peak_idx, len(p_band)):
        if p_band[i] <= half:
            right = i
            break

    if left is None or right is None or left == right:
        fwhm = float("nan")
    else:
        f_left = f_band[left]
        f_right = f_band[right]
        fwhm = float(max(0.0, f_right - f_left))

    return {
        "f_peak_hz": f_peak,
        "hr_bpm": 60.0 * f_peak,
        "prom": prom,
        "snr_db": snr_db,
        "spr": spr,
        "fwhm_hz": fwhm,
    }

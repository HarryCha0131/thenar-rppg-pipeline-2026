from __future__ import annotations

import numpy as np

from .signal import peak_metrics_band, welch_psd


ICA_MAX_ITER = 200
ICA_TOL = 1e-4
HARMONIC_HALF_PROM_MIN = 2.0
HARMONIC_HALF_SPR_MAX = 0.9
HARMONIC_HALF_BAND_HZ = 0.08


def symmetric_decorrelation(W: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    s, u = np.linalg.eigh(W @ W.T)
    s = np.maximum(s, eps)
    return (u @ np.diag(1.0 / np.sqrt(s)) @ u.T) @ W


def fast_ica(
    X: np.ndarray, max_iter: int = ICA_MAX_ITER, tol: float = ICA_TOL
) -> np.ndarray | None:
    n_samples, n_features = X.shape
    if n_samples < n_features:
        return None
    rng = np.random.default_rng(42)
    W = rng.standard_normal((n_features, n_features)).astype(np.float32)
    W = symmetric_decorrelation(W)

    for _ in range(max_iter):
        Wx = W @ X.T
        gwx = np.tanh(Wx)
        g_wx = 1.0 - np.square(gwx)
        W_new = (gwx @ X) / n_samples - (np.diag(np.mean(g_wx, axis=1)) @ W)
        W_new = symmetric_decorrelation(W_new)
        lim = np.max(np.abs(np.abs(np.diag(W_new @ W.T)) - 1.0))
        W = W_new
        if lim < tol:
            break
    S = (W @ X.T).T
    return S


def prepare_multichannel(
    t_valid: np.ndarray, X_valid: np.ndarray
) -> tuple[float, np.ndarray] | None:
    if len(t_valid) < 2:
        return None

    sort_idx = np.argsort(t_valid)
    t_valid = t_valid[sort_idx]
    X_valid = X_valid[sort_idx]

    dt = np.diff(t_valid)
    dt = dt[dt > 0]
    if len(dt) == 0:
        return None

    fs = float(1.0 / np.median(dt))
    if fs <= 0:
        return None

    t_uniform = np.arange(t_valid[0], t_valid[-1], 1.0 / fs)
    if len(t_uniform) < 8:
        return None

    X_uniform = np.zeros((len(t_uniform), X_valid.shape[1]), dtype=np.float32)
    for i in range(X_valid.shape[1]):
        X_uniform[:, i] = np.interp(t_uniform, t_valid, X_valid[:, i])

    X_mean = np.mean(X_uniform, axis=0)
    X_std = np.std(X_uniform, axis=0, ddof=0)
    if np.any(X_std < 1e-6):
        return None

    X_norm = (X_uniform - X_mean) / X_std
    cov = np.cov(X_norm, rowvar=False).astype(np.float64)
    s, u = np.linalg.eigh(cov)
    s = np.maximum(s, 1e-6)
    whitening = (u @ np.diag(1.0 / np.sqrt(s)) @ u.T).astype(np.float32)
    X_white = (X_norm @ whitening).astype(np.float32)
    return fs, X_white


def select_bvp_component(
    components: np.ndarray,
    fs: float,
    f_low: float,
    f_high: float,
    snr_delta_hz: float,
    prev_hr_bpm: float | None,
    hr_jump_max_bpm: float,
) -> tuple[dict, int | None, int]:
    candidates = []
    for i in range(components.shape[1]):
        x = components[:, i]
        psd_res = welch_psd(x, fs, nperseg=256)
        if psd_res is None:
            continue
        freqs, psd = psd_res
        peak = peak_metrics_band(freqs, psd, f_low, f_high, snr_delta_hz)
        if not peak:
            continue

        harmonic_halved = 0
        f_peak = peak.get("f_peak_hz", float("nan"))
        f_half = f_peak * 0.5 if np.isfinite(f_peak) else float("nan")
        if np.isfinite(f_half) and f_low <= f_half <= f_high:
            res = (
                float(freqs[1] - freqs[0]) if len(freqs) > 1 else HARMONIC_HALF_BAND_HZ
            )
            delta = max(HARMONIC_HALF_BAND_HZ, res * 2.0)
            half_peak = peak_metrics_band(
                freqs,
                psd,
                max(f_low, f_half - delta),
                min(f_high, f_half + delta),
                snr_delta_hz,
            )
            if half_peak:
                prom_ok = half_peak.get("prom", float("nan")) >= HARMONIC_HALF_PROM_MIN
                spr_val = half_peak.get("spr", float("nan"))
                spr_ok = np.isfinite(spr_val) and spr_val <= HARMONIC_HALF_SPR_MAX
                if prom_ok and spr_ok:
                    peak = half_peak
                    harmonic_halved = 1

        spr = peak.get("spr", float("nan"))
        spr_clamped = float(np.clip(spr if np.isfinite(spr) else 1.0, 0.0, 1.0))
        score = float(peak.get("prom", 0.0)) * (1.0 - spr_clamped)
        peak["score"] = score
        peak["component_idx"] = i
        peak["harmonic_halved"] = harmonic_halved
        candidates.append(peak)

    if not candidates:
        return {}, None, 0

    best = max(candidates, key=lambda p: p.get("score", -1.0))
    best_idx = int(best.get("component_idx", -1)) if "component_idx" in best else None

    if prev_hr_bpm is not None and np.isfinite(prev_hr_bpm):
        close = [
            p
            for p in candidates
            if np.isfinite(p.get("hr_bpm", float("nan")))
            and abs(p.get("hr_bpm", float("nan")) - prev_hr_bpm) <= hr_jump_max_bpm
        ]
        if close:
            best = max(close, key=lambda p: p.get("score", -1.0))
            best_idx = (
                int(best.get("component_idx", -1)) if "component_idx" in best else None
            )
            return best, best_idx, 1
        return best, best_idx, 0

    return best, best_idx, 1

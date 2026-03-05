from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


P0, P1, P5 = 0, 1, 5

THENAR_RADIUS_SCALE = 1.6
THENAR_EDGE_MARGIN_RATIO = 0.05
THENAR_R_MIN_RATIO = 0.10
THENAR_R_MAX_RATIO = 0.22
THENAR_TRI_MARGIN_RATIO = 0.0

SMOOTH_ALPHA = 0.25
SMOOTH_MIN_ALPHA = 0.08
MAX_STEP_RATIO = 0.12
MAX_RADIUS_STEP_RATIO = 0.15


@dataclass
class RoiSmoothState:
    center: np.ndarray | None = None
    radius: float | None = None


@dataclass
class RoiResult:
    center: np.ndarray | None
    radius: float | None
    rgb_mean: np.ndarray | None
    nir_mean: float | None
    valid_rgb: bool
    valid_nir: bool


def landmarks_to_points(landmarks, frame_shape: tuple[int, int, int]) -> np.ndarray:
    h, w, _ = frame_shape
    return np.array([(lm.x * w, lm.y * h) for lm in landmarks], dtype=np.float32)


def safe_unit(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def line_intersection(
    p: np.ndarray, r: np.ndarray, q: np.ndarray, s: np.ndarray, eps: float = 1e-6
):
    A = np.array([[r[0], -s[0]], [r[1], -s[1]]], dtype=np.float32)
    b = (q - p).astype(np.float32)
    det = float(np.linalg.det(A))
    if abs(det) < eps:
        return False, None
    t, _ = np.linalg.solve(A, b)
    x = p + t * r
    return True, x


def dist_point_to_line(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.linalg.norm(ab))
    if denom < 1e-6:
        return float(np.linalg.norm(pt - a))
    return float(abs(np.cross(ab, pt - a)) / denom)


def point_in_triangle(
    pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> bool:
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1 = sign(pt, a, b)
    d2 = sign(pt, b, c)
    d3 = sign(pt, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def point_to_segment_distance(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-6:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def min_edge_distance_to_triangle(
    pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> float:
    return min(
        point_to_segment_distance(pt, a, b),
        point_to_segment_distance(pt, b, c),
        point_to_segment_distance(pt, c, a),
    )


def clamp_center_into_triangle(
    center: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, margin: float
) -> np.ndarray:
    centroid = (a + b + c) / 3.0
    x = center.astype(np.float32)
    for _ in range(12):
        inside = point_in_triangle(x, a, b, c)
        min_edge = min_edge_distance_to_triangle(x, a, b, c)
        if inside and min_edge >= margin:
            return x
        x = x + 0.5 * (centroid - x)
    return x


def compute_thenar_roi(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    if points is None or len(points) <= max(P0, P1, P5):
        return None

    p0 = points[P0].astype(np.float32)
    p1 = points[P1].astype(np.float32)
    p5 = points[P5].astype(np.float32)

    L = float(np.linalg.norm(p5 - p0))
    if L < 1e-3:
        return None

    u01 = safe_unit(p1 - p0)
    u05 = safe_unit(p5 - p0)
    bis = safe_unit(u01 + u05)
    if float(np.linalg.norm(bis)) < 1e-6:
        bis = u01

    m05 = 0.5 * (p0 + p5)
    dir_m = safe_unit(p1 - m05)
    if float(np.linalg.norm(dir_m)) < 1e-6:
        dir_m = safe_unit(p1 - p0)

    ok_inter, c = line_intersection(p0, bis, m05, dir_m)
    if (not ok_inter) or (c is None):
        c = p0 + 0.55 * (p1 - p0) + 0.18 * (p5 - p0)

    c = clamp_center_into_triangle(c, p0, p1, p5, THENAR_TRI_MARGIN_RATIO * L)
    r0 = dist_point_to_line(c, p0, p5)
    r = r0 * THENAR_RADIUS_SCALE - THENAR_EDGE_MARGIN_RATIO * L
    r = float(np.clip(r, THENAR_R_MIN_RATIO * L, THENAR_R_MAX_RATIO * L))
    return c, r


def _roi_channel_means(
    frame: np.ndarray, center: np.ndarray, radius: float
) -> np.ndarray | None:
    size = int(max(2.0, radius * 2.0))
    crop = cv2.getRectSubPix(frame, (size, size), (float(center[0]), float(center[1])))
    if crop is None or crop.size == 0 or crop.ndim != 3 or crop.shape[2] < 3:
        return None

    r = float(max(radius, 1.0))
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) * 0.5
    mask = (xx - c) ** 2 + (yy - c) ** 2 <= r**2
    if not np.any(mask):
        return None

    b = crop[:, :, 0].astype(np.float32)
    g = crop[:, :, 1].astype(np.float32)
    r_ch = crop[:, :, 2].astype(np.float32)
    return np.array(
        [np.mean(r_ch[mask]), np.mean(g[mask]), np.mean(b[mask])], dtype=np.float32
    )


def _roi_intensity_mean(
    frame: np.ndarray, center: np.ndarray, radius: float
) -> float | None:
    size = int(max(2.0, radius * 2.0))
    crop = cv2.getRectSubPix(frame, (size, size), (float(center[0]), float(center[1])))
    if crop is None or crop.size == 0:
        return None

    r = float(max(radius, 1.0))
    yy, xx = np.ogrid[:size, :size]
    c = (size - 1) * 0.5
    mask = (xx - c) ** 2 + (yy - c) ** 2 <= r**2
    if not np.any(mask):
        return None

    if crop.ndim == 2:
        val = crop.astype(np.float32)
    else:
        val = np.mean(crop.astype(np.float32), axis=2)
    return float(np.mean(val[mask]))


def _hand_scale(points: np.ndarray | None) -> float | None:
    if points is None or len(points) <= P5:
        return None
    p0 = points[P0].astype(np.float32)
    p5 = points[P5].astype(np.float32)
    L0 = float(np.linalg.norm(p5 - p0))
    if L0 >= 1e-3:
        return L0
    return None


def smooth_roi(
    measurement: tuple[np.ndarray, float] | None,
    state: RoiSmoothState,
    hand_scale: float | None,
) -> tuple[np.ndarray, float] | None:
    if measurement is None:
        return (
            (state.center, state.radius)
            if state.center is not None and state.radius is not None
            else None
        )

    c_meas, r_meas = measurement
    if state.center is None or state.radius is None:
        state.center = c_meas
        state.radius = float(r_meas)
        return state.center, state.radius

    L = (
        float(hand_scale)
        if hand_scale is not None
        else float(np.linalg.norm(c_meas - state.center))
    )
    max_step = max(1e-6, MAX_STEP_RATIO * max(L, 1.0))
    delta = c_meas - state.center
    dist = float(np.linalg.norm(delta))
    if dist > max_step:
        c_used = state.center + (delta / max(dist, 1e-6)) * max_step
    else:
        c_used = c_meas

    max_r_step = MAX_RADIUS_STEP_RATIO * max(state.radius, 1e-6)
    dr = float(r_meas - state.radius)
    if abs(dr) > max_r_step:
        r_used = float(state.radius + np.sign(dr) * max_r_step)
    else:
        r_used = float(r_meas)

    alpha = max(SMOOTH_MIN_ALPHA, SMOOTH_ALPHA)
    state.center = (1 - alpha) * state.center + alpha * c_used
    state.radius = float((1 - alpha) * state.radius + alpha * r_used)
    return state.center, state.radius


class ThenarRoiTracker:
    def __init__(self) -> None:
        self.state = RoiSmoothState()

    def update(self, points: np.ndarray | None) -> tuple[np.ndarray, float] | None:
        if points is None:
            return smooth_roi(None, self.state, None)
        hand_scale = _hand_scale(points)
        measurement = compute_thenar_roi(points)
        return smooth_roi(measurement, self.state, hand_scale)

    def extract_means(
        self,
        rgb: np.ndarray | None,
        nir: np.ndarray | None,
        roi: tuple[np.ndarray, float] | None,
    ) -> RoiResult:
        if roi is None:
            return RoiResult(
                center=None,
                radius=None,
                rgb_mean=None,
                nir_mean=None,
                valid_rgb=False,
                valid_nir=False,
            )

        center, radius = roi
        rgb_mean = None
        nir_mean = None

        if rgb is not None:
            rgb_mean = _roi_channel_means(rgb, center, radius)

        if nir is not None:
            nir_mean = _roi_intensity_mean(nir, center, radius)

        return RoiResult(
            center=center,
            radius=radius,
            rgb_mean=rgb_mean,
            nir_mean=nir_mean,
            valid_rgb=rgb_mean is not None,
            valid_nir=nir_mean is not None,
        )

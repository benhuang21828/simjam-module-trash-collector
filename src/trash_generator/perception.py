"""Zero-training onboard RGB-D perception for TIAGo++ sidewalk trash collection.

Phase 2 (pure local RGB+depth, zero API keys, zero heavy dependencies):
- Decodes Viam `image/vnd.viam.dep` (`DEPTHMAP`) + optional RGB JPEG/PNG from `head-cam`.
- Unprojects metric depth into 3D points using `head-cam` pinhole intrinsics.
- Transforms points `head-cam -> tiago-base -> world` using live frame pose + `odometry`.
- Subtracts the flat `z = 0` NYC sidewalk plane and crops to the sidewalk ROI.
- Clusters remaining points with pure-NumPy grid connected components (no OpenCV/SciPy needed).
- Compensates single-view front-surface depth bias along the horizontal viewing ray for ~2-4 mm
  grasp-center accuracy, computes PCA major-axis yaw for horizontal toppled cans/bottles,
  and stores exact 2D RGB bounding boxes so Phase 5 can attach optional Gemini crop-labeling
  with zero rework.
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class DetectedTrash:
    """One trash object localized from onboard `head-cam` RGB-D."""

    cluster_id: int
    center_world_m: Tuple[float, float, float]
    grasp_xyz_m: Tuple[float, float, float]
    size_xyz_m: Tuple[float, float, float]
    principal_yaw_rad: float
    toppled: bool
    category: str
    label_source: str
    bbox_px: Tuple[int, int, int, int]
    mean_rgb: Tuple[float, float, float]
    point_count: int
    camera_distance_m: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def decode_viam_depth_map(raw_bytes: bytes) -> np.ndarray:
    """Decode Viam `image/vnd.viam.dep` (`DEPTHMAP` big-endian uint16 mm) to float64 meters `(H, W)`."""
    if len(raw_bytes) < 24:
        raise ValueError(f"Depth buffer too short ({len(raw_bytes)} bytes)")
    magic, width, height = struct.unpack(">8sQQ", raw_bytes[:24])
    if magic != b"DEPTHMAP":
        raise ValueError(f"Unexpected depth magic {magic!r}; expected b'DEPTHMAP'")
    expected = 24 + width * height * 2
    if len(raw_bytes) < expected:
        raise ValueError(f"Depth buffer truncated: got {len(raw_bytes)}, expected {expected}")
    depth_mm = np.frombuffer(raw_bytes[24:expected], dtype=">u2").reshape((height, width))
    return depth_mm.astype(np.float64) / 1000.0


def decode_rgb_image(raw_bytes: Optional[bytes]) -> Optional[np.ndarray]:
    """Decode JPEG/PNG bytes to float32 RGB array in `[0, 1]` `(H, W, 3)` if Pillow is available."""
    if not raw_bytes:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    with Image.open(io.BytesIO(raw_bytes)) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return arr


def ov_to_rotation_matrix(ox: float, oy: float, oz: float, theta_deg: float) -> np.ndarray:
    """Convert a Viam orientation vector `(ox, oy, oz, theta_deg)` to a `3x3` rotation matrix.

    Follows RDK's spherical orientation-vector convention (`Rz(lon) @ Ry(lat) @ Rz(theta)`),
    verified against `MotionService.GetPose("head-cam", "tiago-base")` on live Isaac Sim.
    """
    norm = math.sqrt(ox * ox + oy * oy + oz * oz)
    if norm < 1e-12:
        ox, oy, oz = 0.0, 0.0, 1.0
    else:
        ox, oy, oz = ox / norm, oy / norm, oz / norm

    lat = math.acos(max(-1.0, min(1.0, oz)))
    lon = math.atan2(oy, ox) if math.hypot(ox, oy) > 1e-12 else 0.0
    theta = math.radians(theta_deg)

    cl, sl = math.cos(lon), math.sin(lon)
    ca, sa = math.cos(lat), math.sin(lat)
    ct, st = math.cos(theta), math.sin(theta)

    rz1 = np.array([[cl, -sl, 0.0], [sl, cl, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
    rz2 = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz1 @ ry @ rz2


def _classify_local(
    dx: float,
    dy: float,
    z_max: float,
    toppled: bool,
    mean_rgb: Tuple[float, float, float],
) -> str:
    """Deterministic zero-key local classifier from 3D depth geometry + mean RGB."""
    r, g, b = mean_rgb
    horiz_max = max(dx, dy)
    # Small compact low object -> crumpled paper ball
    if z_max < 0.052 and horiz_max < 0.068:
        return "paper_ball"
    # Toppled elongated cylinder -> water bottle (longer) vs soda can
    if toppled:
        if horiz_max >= 0.122:
            return "water_bottle"
        return "soda_can"
    # Tall upright cylinder -> water bottle
    if z_max >= 0.125:
        return "water_bottle"
    # Medium-height square-ish warm/kraft box -> snack carton
    if 0.062 <= z_max <= 0.095:
        return "snack_carton"
    # ~95-124 mm upright cylinder -> soda can (higher chroma) vs coffee cup (neutral/tan/cream)
    chroma = max(r, g, b) - min(r, g, b)
    if chroma >= 0.12 and (b > r + 0.08 or g > r + 0.08 or r > b + 0.18):
        return "soda_can"
    return "coffee_cup"


def _min_area_rect_yaw_rad(xy: np.ndarray, step_deg: float = 1.0) -> float:
    """Yaw (radians in [-pi/4, pi/4]) of the minimum-area bounding rectangle of a 2D point cloud.

    A box's faces repeat every 90 degrees, so the result is folded into [-45, 45] degrees.
    """
    if len(xy) < 3:
        return 0.0
    centered = xy - xy.mean(axis=0, keepdims=True)
    best_area = math.inf
    best_deg = 0.0
    deg = 0.0
    while deg < 90.0:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        u = centered[:, 0] * c + centered[:, 1] * s
        v = -centered[:, 0] * s + centered[:, 1] * c
        area = float((u.max() - u.min()) * (v.max() - v.min()))
        if area < best_area:
            best_area = area
            best_deg = deg
        deg += step_deg
    if best_deg > 45.0:
        best_deg -= 90.0
    return math.radians(best_deg)


def _pca_major_yaw_rad(xy: np.ndarray) -> float:
    """Principal XY orientation angle (radians in [-pi/2, pi/2]) of a 2D point cloud."""
    if len(xy) < 3:
        return 0.0
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(xy) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    yaw = math.atan2(float(major[1]), float(major[0]))
    if yaw > math.pi / 2.0:
        yaw -= math.pi
    elif yaw < -math.pi / 2.0:
        yaw += math.pi
    return yaw


def detect_trash_from_rgbd(
    depth_m: np.ndarray,
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_pose_in_base: Dict[str, float],
    base_world_xy_yaw: Tuple[float, float, float],
    rgb_img: Optional[np.ndarray] = None,
    roi_x_m: Tuple[float, float] = (0.58, 2.66),
    roi_y_m: Tuple[float, float] = (-1.02, 1.02),
    roi_z_m: Tuple[float, float] = (0.011, 0.24),
    cluster_cell_m: float = 0.035,
    min_cluster_points: int = 15,
    max_depth_m: float = 4.5,
) -> List[DetectedTrash]:
    """Localize and classify all visible trash items on the NYC sidewalk from one RGB-D frame.

    Parameters
    ----------
    depth_m : `(H, W)` float array in meters.
    fx, fy, cx, cy : pinhole intrinsics from `head-cam` `get_properties()`.
    cam_pose_in_base : dict with keys `x, y, z` (mm) and `oX, oY, oZ, theta` (deg)
        from `motion.get_pose("head-cam", "tiago-base")`.
    base_world_xy_yaw : `(bx_m, by_m, yaw_rad)` from `odometry`.
    rgb_img : optional `(H, W, 3)` float RGB in `[0, 1]`.
    """
    h, w = depth_m.shape
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = (depth_m > 0.20) & (depth_m < max_depth_m)
    if not np.any(valid):
        return []

    z_c = depth_m[valid]
    u_v = u_grid[valid]
    v_v = v_grid[valid]
    x_c = (u_v - cx) * z_c / fx
    y_c = (v_v - cy) * z_c / fy
    pts_cam = np.stack([x_c, y_c, z_c], axis=1)

    # head-cam -> tiago-base
    r_cb = ov_to_rotation_matrix(
        float(cam_pose_in_base.get("oX", cam_pose_in_base.get("o_x", 0.0))),
        float(cam_pose_in_base.get("oY", cam_pose_in_base.get("o_y", 0.0))),
        float(cam_pose_in_base.get("oZ", cam_pose_in_base.get("o_z", 1.0))),
        float(cam_pose_in_base.get("theta", 0.0)),
    )
    t_cb = np.array(
        [
            float(cam_pose_in_base["x"]) / 1000.0,
            float(cam_pose_in_base["y"]) / 1000.0,
            float(cam_pose_in_base["z"]) / 1000.0,
        ],
        dtype=np.float64,
    )
    pts_base = (pts_cam @ r_cb.T) + t_cb

    # tiago-base -> world
    bx, by, yaw = base_world_xy_yaw
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    r_bw = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_bw = np.array([bx, by, 0.0], dtype=np.float64)
    pts_world = (pts_base @ r_bw.T) + t_bw
    cam_origin_w = (t_cb @ r_bw.T) + t_bw

    # Sidewalk ROI + exclude robot's own body/arms (< 0.42 m from base center)
    dist_from_base = np.hypot(pts_world[:, 0] - bx, pts_world[:, 1] - by)
    roi = (
        (pts_world[:, 0] >= roi_x_m[0])
        & (pts_world[:, 0] <= roi_x_m[1])
        & (pts_world[:, 1] >= roi_y_m[0])
        & (pts_world[:, 1] <= roi_y_m[1])
        & (pts_world[:, 2] >= roi_z_m[0])
        & (pts_world[:, 2] <= roi_z_m[1])
        & (dist_from_base >= 0.42)
    )
    if not np.any(roi):
        return []

    obj_pts = pts_world[roi]
    obj_u = u_v[roi].astype(np.int32)
    obj_v = v_v[roi].astype(np.int32)

    # Pure-NumPy 2D spatial-hash connected components in XY
    gx = np.floor(obj_pts[:, 0] / cluster_cell_m).astype(np.int32)
    gy = np.floor(obj_pts[:, 1] / cluster_cell_m).astype(np.int32)
    grid: Dict[Tuple[int, int], List[int]] = {}
    for idx in range(len(obj_pts)):
        key = (int(gx[idx]), int(gy[idx]))
        grid.setdefault(key, []).append(idx)

    visited = set()
    detections: List[DetectedTrash] = []
    for key in list(grid.keys()):
        if key in visited:
            continue
        stack = [key]
        comp: List[int] = []
        visited.add(key)
        while stack:
            ck = stack.pop()
            comp.extend(grid[ck])
            for ox_i in (-1, 0, 1):
                for oy_i in (-1, 0, 1):
                    nk = (ck[0] + ox_i, ck[1] + oy_i)
                    if nk in grid and nk not in visited:
                        visited.add(nk)
                        stack.append(nk)

        if len(comp) < min_cluster_points:
            continue

        cpts = obj_pts[comp]
        lo = cpts.min(axis=0)
        hi = cpts.max(axis=0)
        dx = float(hi[0] - lo[0])
        dy = float(hi[1] - lo[1])
        z_max = float(hi[2])
        # Reject implausibly huge non-trash blobs (e.g. accidental wall/bin sliver)
        if max(dx, dy) > 0.25 or z_max > 0.22:
            continue

        # Single-view depth sees the front surface; push center slightly along the camera viewing ray
        # by ~half the visible narrow width (~14 mm for 56 mm cylinders, ~10 mm for paper balls)
        raw_xy = cpts[:, :2].mean(axis=0)
        ray = raw_xy - cam_origin_w[:2]
        ray_dist = float(np.linalg.norm(ray))
        toppled = (max(dx, dy) > 1.35 * z_max) and (z_max <= 0.072)
        est_half_depth = min(0.018, max(0.008, 0.28 * min(dx, dy, z_max)))
        if ray_dist > 1e-6:
            comp_xy = raw_xy + (ray / ray_dist) * est_half_depth
        else:
            comp_xy = raw_xy

        center_z = round(z_max / 2.0, 4)
        # TIAGo left gripper finger pads span [z_cmd - 18.8 mm, z_cmd + 69.4 mm].
        # Targeting ~40% of object height clamped to [24 mm, 70 mm] keeps fingertips >= 5 mm
        # above the sidewalk on 45 mm balls/toppled cans and grabs bottles on their main body.
        grasp_z = round(max(0.024, min(0.070, z_max * 0.42)), 4)

        yaw_pca = _pca_major_yaw_rad(cpts[:, :2])

        cu = obj_u[comp]
        cv = obj_v[comp]
        bbox = (int(cu.min()), int(cv.min()), int(cu.max()), int(cv.max()))

        if rgb_img is not None and rgb_img.shape[0] == h and rgb_img.shape[1] == w:
            pix = rgb_img[cv, cu]
            mean_rgb = (
                round(float(pix[:, 0].mean()), 3),
                round(float(pix[:, 1].mean()), 3),
                round(float(pix[:, 2].mean()), 3),
            )
        else:
            mean_rgb = (0.5, 0.5, 0.5)

        category = _classify_local(dx, dy, z_max, toppled, mean_rgb)
        if category == "snack_carton":
            # Boxes need their face direction, not the PCA axis (near-square footprints make PCA
            # arbitrary). The minimum-area bounding rectangle gives the face yaw.
            yaw_pca = _min_area_rect_yaw_rad(cpts[:, :2])
        detections.append(
            DetectedTrash(
                cluster_id=0,
                center_world_m=(round(float(comp_xy[0]), 4), round(float(comp_xy[1]), 4), center_z),
                grasp_xyz_m=(round(float(comp_xy[0]), 4), round(float(comp_xy[1]), 4), grasp_z),
                size_xyz_m=(round(dx, 4), round(dy, 4), round(z_max, 4)),
                principal_yaw_rad=round(yaw_pca, 4),
                toppled=toppled,
                category=category,
                label_source="depth_rgb",
                bbox_px=bbox,
                mean_rgb=mean_rgb,
                point_count=len(comp),
                camera_distance_m=round(ray_dist, 3),
            )
        )

    detections.sort(key=lambda d: (d.center_world_m[0], d.center_world_m[1]))
    for idx, det in enumerate(detections, start=1):
        det.cluster_id = idx
    return detections


def merge_detections(
    existing: Sequence[DetectedTrash],
    new_items: Sequence[DetectedTrash],
    merge_radius_m: float = 0.09,
) -> List[DetectedTrash]:
    """Merge multi-view detections, preferring the closer / higher-point-count observation."""
    merged: List[DetectedTrash] = list(existing)
    r2 = merge_radius_m * merge_radius_m
    for cand in new_items:
        cx, cy, _ = cand.center_world_m
        matched_idx: Optional[int] = None
        best_d2 = r2
        for i, prev in enumerate(merged):
            px, py, _ = prev.center_world_m
            d2 = (cx - px) ** 2 + (cy - py) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                matched_idx = i
        if matched_idx is None:
            merged.append(cand)
        else:
            prev = merged[matched_idx]
            if cand.point_count > prev.point_count or cand.camera_distance_m < prev.camera_distance_m - 0.15:
                merged[matched_idx] = cand

    merged.sort(key=lambda d: (d.center_world_m[0], d.center_world_m[1]))
    for idx, det in enumerate(merged, start=1):
        det.cluster_id = idx
    return merged

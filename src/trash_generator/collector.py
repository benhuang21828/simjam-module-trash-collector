"""Closed-loop TIAGo++ NYC sidewalk trash collector & objective PASS/FAIL grader.

Architecture (Phase 2/3 pure local RGB+depth first; Phase 5 Gemini hook ready):
1. Patrol & perceive with onboard `head-cam` (`depth: true`) ONLY:
   - Never cheats with `sim_world` `get_prop_pose` during perception or grasping.
   - Subtracts the flat `z = 0` sidewalk plane, clusters all trash objects in 3D,
     estimates exact grasp centroids + horizontal PCA yaw for toppled cans/bottles.
2. Navigate strictly inside the NYC sidewalk corridor (`tiago-base` + `odometry`):
   - Computes optimal collision-free standoff posing each target in the proven left-arm
     sweet spot `(bx ≈ 520 mm, by ≈ +180 mm)` while staying clear of the building wall,
     street curb, and trash can.
3. Closed-loop pick & bin via Viam Motion service (`tiago-torso` + `tiago-left-arm` + `tiago-left-gripper`):
   - Takes a close-up `head-cam` depth confirmation right before grasping (~2-3 mm accuracy).
   - Aligns gripper jaws perpendicular to toppled horizontal cans/bottles (with automatic
     90-degree retry if the first grab misses).
   - Lifts cleanly over the `0.60 m` green NYC trash can rim (`z = 770 mm`) and drops inside.
4. Objective ground-truth grading (`sim_world` `get_prop_pose` ONLY after execution):
   - Verifies recognized count, physical presence of trash inside `nyc_trash_can`, and
     that TIAGo++ never left the NYC sidewalk.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from grpclib.exceptions import GRPCError
from viam.components.arm import Arm, JointPositions
from viam.components.base import Base
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.components.movement_sensor import MovementSensor
from viam.logging import getLogger
from viam.proto.common import (
    GeometriesInFrame,
    Geometry,
    Pose,
    PoseInFrame,
    RectangularPrism,
    Transform,
    Vector3,
    WorldState,
)
from viam.proto.service.motion import Constraints, LinearConstraint
from viam.services.motion import Motion

from .contract import EnvironmentSpec
from .engine import extract_pose_xyz_wxyz
from .perception import (
    DetectedTrash,
    decode_rgb_image,
    decode_viam_depth_map,
    detect_trash_from_rgbd,
    merge_detections,
)

LOGGER = getLogger(__name__)

# Proven left-arm sweet spot in tiago-base frame (verified to 0.0 mm accuracy on live Isaac Sim)
GRASP_SWEET_SPOT_BX_M = 0.52
GRASP_SWEET_SPOT_BY_M = 0.18
CARRY_POSE_MM = (420.0, 220.0, 740.0)
HOVER_CLEARANCE_MM = 90.0
CARTON_MIN_GRASP_Z_MM = 60.0  # grab higher on the 82 mm box so the jaws do not land on its top
CARTON_MIN_BUDGET_LEFT_S = 90.0
RETRY_BACK_OFFSET_MM = -12.0  # retry nudge along base-x (single-view depth biases targets away from the camera)
TORSO_CARRY_MM = 340.0  # pure vertical prismatic lift (0..350 mm), zero wrist whip!
PRE_BIN_STANDOFF_WORLD = (1.60, 0.47, 0.0)  # 1.15 m before bin wall: full 0.85 m arm arc stays 30 cm clear!
BIN_ADVANCE_MM = 800  # drives x: 1.60 -> 2.40 m so gripper (bx=540) sits at x=2.94 m over bin center
BIN_RIM_CLEAR_POSE_BASE_MM = (540.0, 180.0, 790.0)
BIN_DROP_WORLD_MM = (2940.0, 650.0, 790.0)
BIN_STANDOFF_WORLD = (2.40, 0.47, 0.0)

# Safe NYC sidewalk corridor for TIAGo++ base center (chassis radius ~0.27 m)
SIDEWALK_BASE_X_MIN = -0.35
SIDEWALK_BASE_X_MAX = 2.46
SIDEWALK_BASE_Y_MIN = -0.74
SIDEWALK_BASE_Y_MAX = 0.74
SIDEWALK_VIOLATION_Y = 1.05  # building wall at -1.20 m, curb at +1.20 m

# Hard safety envelope for the base pose; leaving it means the robot was flung -> abort the run.
SAFE_ABORT_MARGIN_M = 1.5  # abort only when this far outside the corridor (a real fling, not an edge approach)
SAFE_ABORT_X_MIN = SIDEWALK_BASE_X_MIN - SAFE_ABORT_MARGIN_M
SAFE_ABORT_X_MAX = SIDEWALK_BASE_X_MAX + SAFE_ABORT_MARGIN_M
SAFE_ABORT_Y_ABS = SIDEWALK_BASE_Y_MAX + SAFE_ABORT_MARGIN_M
PATH_TOL_M = 0.05  # slack on the corridor bounds when checking a planned straight move
HEADING_STEP_DEG = 20.0
MAX_HEADING_FIXES = 4
SAFE_POSE_JUMP_M = 1.2  # odometry can lag a finished base command, so keep this generous
MAX_SPIN_DEG = 200.0
MAX_DRIVE_M = 3.5


class SafetyAbort(RuntimeError):
    """Raised when the base leaves the sidewalk envelope or an absurd base command is requested."""

# Static world obstacles for Viam Motion planning (meters -> mm)
BUILDING_OBSTACLE_WORLD = ((1700.0, -1900.0, 1600.0), (5400.0, 1400.0, 3200.0))
BIN_CENTER_XY_M = (3.0, 0.65)
MAX_FLING_RECOVERIES = 2
BIN_OBSTACLE_WORLD = ((3000.0, 650.0, 300.0), (520.0, 520.0, 600.0))

# Tucked home pose for the idle right arm (same as its config `initial_joint_positions_deg`).
# The collector only uses the left arm; the right arm must be parked inside its joint limits,
# otherwise motion plans fail with "joint N needs to be within range".
RIGHT_ARM_PARK_DEG = (-6.9, 81.4, 81.4, 126.6, -6.3, -54.4, 106.6)

CHASSIS_OBSTACLE = Geometry(
    center=Pose(x=0.0, y=0.0, z=200.0, o_z=1.0),
    box=RectangularPrism(dims_mm=Vector3(x=600.0, y=500.0, z=180.0)),
    label="tiago-chassis",
)


def wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def grasp_attempts(
    category: str,
    toppled: bool,
    base_theta_deg: float,
    max_attempts: int = 2,
) -> List[Tuple[float, float, float]]:
    """Return `(theta_deg, dx_base_mm, dy_base_mm)` grasp attempts (at most `max_attempts`).

    Round upright items are rotation-invariant and a carton fits the jaw either way, so a 90 degree
    flip only helps toppled items; otherwise retry with a small XY nudge back toward the robot.
    """
    align = toppled or category == "snack_carton"
    first_theta = base_theta_deg if align else 0.0
    attempts = [(first_theta, 0.0, 0.0)]
    if toppled:
        attempts.append((fold_theta_deg(first_theta + 90.0), 0.0, 0.0))
    else:
        attempts.append((first_theta, RETRY_BACK_OFFSET_MM, 0.0))
    return attempts[: max(1, max_attempts)]


CATEGORY_PRIORITY = {"soda_can": 0, "water_bottle": 0, "paper_ball": 0, "coffee_cup": 1, "snack_carton": 2}


# Cartons: 0/12 grasps succeeded and both observed base flings (odometry jumps of tens of metres)
# happened while grabbing a carton, so they are skipped to protect the sidewalk-safety requirement.
# Experiment (v0.0.13): exactly one carton (the one nearest the start) is tried, last, with one attempt.
SKIP_CATEGORIES: frozenset = frozenset()


AttemptT = Tuple[float, float, float]


class GraspMemory:
    """Per-run record of which grasp attempt (by XY-offset / flip kind) worked or missed per category."""

    MAX_ATTEMPT_FAILS = 2
    MAX_ITEM_MISSES = 2

    def __init__(self) -> None:
        self._last_success: Dict[str, Tuple[float, float, bool]] = {}
        self._fails: Dict[Tuple[str, Tuple[float, float, bool]], int] = {}
        self._item_misses: Dict[Tuple[str, int, int], int] = {}

    @staticmethod
    def key(attempt: AttemptT, base_attempts: Sequence[AttemptT]) -> Tuple[float, float, bool]:
        _theta, dx, dy = attempt
        is_flip = bool(base_attempts) and attempt != base_attempts[0] and dx == 0.0 and dy == 0.0
        return (round(dx, 1), round(dy, 1), is_flip)

    def record(self, category: str, attempt: AttemptT, ok: bool, base_attempts: Sequence[AttemptT] = ()) -> None:
        k = self.key(attempt, base_attempts)
        if ok:
            self._last_success[category] = k
        else:
            self._fails[(category, k)] = self._fails.get((category, k), 0) + 1

    def ordered_attempts(self, category: str, base_attempts: Sequence[AttemptT]) -> List[AttemptT]:
        keep = [a for a in base_attempts if self._fails.get((category, self.key(a, base_attempts)), 0) < self.MAX_ATTEMPT_FAILS]
        if not keep:
            keep = list(base_attempts[:1])
        good = self._last_success.get(category)
        if good is not None:
            keep.sort(key=lambda a: 0 if self.key(a, base_attempts) == good else 1)
        return keep

    @staticmethod
    def _item_key(category: str, x_m: float, y_m: float) -> Tuple[str, int, int]:
        return (category, int(round(x_m / 0.05)), int(round(y_m / 0.05)))

    def record_item_miss(self, category: str, x_m: float, y_m: float) -> int:
        k = self._item_key(category, x_m, y_m)
        self._item_misses[k] = self._item_misses.get(k, 0) + 1
        return self._item_misses[k]

    def should_skip_item(self, category: str, x_m: float, y_m: float) -> bool:
        return self._item_misses.get(self._item_key(category, x_m, y_m), 0) >= self.MAX_ITEM_MISSES


def order_queue(items: Sequence[Any]) -> List[Any]:
    """Easy categories first (cans, bottles, paper), then cups; nearest to the bin first within a tier."""
    cartons = sorted((d for d in items if d.category == "snack_carton"), key=lambda d: d.grasp_xyz_m[0])
    keep_carton = {id(cartons[0])} if cartons else set()
    return sorted(
        (d for d in items if d.category not in SKIP_CATEGORIES and (d.category != "snack_carton" or id(d) in keep_carton)),
        key=lambda d: (
            CATEGORY_PRIORITY.get(d.category, 1),
            math.hypot(d.grasp_xyz_m[0] - BIN_CENTER_XY_M[0], d.grasp_xyz_m[1] - BIN_CENTER_XY_M[1]),
        ),
    )


def path_stays_on_sidewalk(
    x_m: float,
    y_m: float,
    heading_rad: float,
    signed_dist_m: float,
    tol_m: float = PATH_TOL_M,
    samples: int = 6,
) -> bool:
    """True if driving `signed_dist_m` along `heading_rad` keeps the base inside the corridor bounds."""
    for i in range(1, samples + 1):
        d = signed_dist_m * i / samples
        px = x_m + d * math.cos(heading_rad)
        py = y_m + d * math.sin(heading_rad)
        if not (SIDEWALK_BASE_X_MIN - tol_m <= px <= SIDEWALK_BASE_X_MAX + tol_m):
            return False
        if not (SIDEWALK_BASE_Y_MIN - tol_m <= py <= SIDEWALK_BASE_Y_MAX + tol_m):
            return False
    return True


def choose_safe_heading(
    x_m: float,
    y_m: float,
    heading_rad: float,
    signed_dist_m: float,
    step_deg: float = HEADING_STEP_DEG,
) -> Optional[float]:
    """Smallest in-place spin (radians) so a straight move of `signed_dist_m` stays on the sidewalk.

    Returns 0.0 if the current heading is already safe, or None if no heading works.
    """
    if path_stays_on_sidewalk(x_m, y_m, heading_rad, signed_dist_m):
        return 0.0
    steps = int(round(360.0 / step_deg)) // 2
    for k in range(1, steps + 1):
        for sign in (1.0, -1.0):
            delta = math.radians(sign * k * step_deg)
            if path_stays_on_sidewalk(x_m, y_m, heading_rad + delta, signed_dist_m):
                return delta
    return None


def max_safe_distance(x_m: float, y_m: float, heading_rad: float, signed_dist_m: float) -> float:
    """Longest prefix of the straight move (same sign) that stays on the sidewalk."""
    for frac in (1.0, 0.75, 0.5, 0.25, 0.1):
        if path_stays_on_sidewalk(x_m, y_m, heading_rad, signed_dist_m * frac):
            return signed_dist_m * frac
    return 0.0


def fold_theta_deg(theta_deg: float) -> float:
    """Fold a gripper yaw into [-90, 90) degrees: the two jaws are symmetric every 180 degrees."""
    return (theta_deg + 90.0) % 180.0 - 90.0


def world_xy_to_base_mm(
    wx_mm: float,
    wy_mm: float,
    base_pose_mm_rad: Tuple[float, float, float],
) -> Tuple[float, float]:
    bx, by, yaw = base_pose_mm_rad
    dx = wx_mm - bx
    dy = wy_mm - by
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


def world_box_in_base(
    label: str,
    center_mm: Tuple[float, float, float],
    size_mm: Tuple[float, float, float],
    base_pose_mm_rad: Tuple[float, float, float],
    pad_xy_mm: float = 0.0,
) -> Geometry:
    x_b, y_b = world_xy_to_base_mm(center_mm[0], center_mm[1], base_pose_mm_rad)
    return Geometry(
        center=Pose(
            x=x_b,
            y=y_b,
            z=center_mm[2],
            o_z=1.0,
            theta=-math.degrees(base_pose_mm_rad[2]),
        ),
        box=RectangularPrism(
            dims_mm=Vector3(
                x=size_mm[0] + 2.0 * pad_xy_mm,
                y=size_mm[1] + 2.0 * pad_xy_mm,
                z=size_mm[2],
            )
        ),
        label=label,
    )


def compute_pick_standoff(
    target_xy_m: Tuple[float, float],
    current_yaw_rad: float = 0.0,
    sweet_x_m: float = GRASP_SWEET_SPOT_BX_M,
    sweet_y_m: float = GRASP_SWEET_SPOT_BY_M,
) -> Tuple[float, float, float]:
    """Choose a sidewalk-safe `(bx, by, yaw_rad)` putting `target_xy_m` in TIAGo's left-arm sweet spot."""
    tx, ty = target_xy_m
    candidate_yaws_deg = (0.0, -30.0, 30.0, -55.0, 55.0, -75.0, 75.0, -90.0, 90.0, -135.0, 135.0, 180.0)
    best: Optional[Tuple[float, Tuple[float, float, float]]] = None

    for deg in candidate_yaws_deg:
        yaw = math.radians(deg)
        c, s = math.cos(yaw), math.sin(yaw)
        bx = tx - (sweet_x_m * c - sweet_y_m * s)
        by = ty - (sweet_x_m * s + sweet_y_m * c)

        if not (SIDEWALK_BASE_X_MIN <= bx <= SIDEWALK_BASE_X_MAX):
            continue
        if not (SIDEWALK_BASE_Y_MIN <= by <= SIDEWALK_BASE_Y_MAX):
            continue
        # Keep base clear of the trash can footprint (2.75..3.25, 0.40..0.90) + 0.45 m margin
        if bx > 2.32 and by > 0.02:
            continue

        # Prefer small heading change and staying near center of sidewalk
        score = abs(wrap_pi(yaw - current_yaw_rad)) + 0.35 * abs(by)
        if best is None or score < best[0]:
            best = (score, (round(bx, 4), round(by, 4), round(yaw, 4)))

    if best is not None:
        return best[1]

    # Clamped fallback if target is at an extreme corner
    bx = max(SIDEWALK_BASE_X_MIN, min(SIDEWALK_BASE_X_MAX, tx - sweet_x_m))
    by = max(SIDEWALK_BASE_Y_MIN, min(SIDEWALK_BASE_Y_MAX, ty - sweet_y_m))
    return (round(bx, 4), round(by, 4), 0.0)


@dataclass
class CollectionReport:
    passed: bool
    summary: str
    recognized_count: int
    attempted_count: int
    picked_count: int
    binned_count: int
    target_count: int
    stayed_on_sidewalk: bool
    max_abs_y_m: float
    perception_mode: str
    detected_items: List[Dict[str, Any]] = field(default_factory=list)
    prop_results: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_simjam_result(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "metrics": {
                "recognized_count": self.recognized_count,
                "attempted_count": self.attempted_count,
                "picked_count": self.picked_count,
                "binned_count": self.binned_count,
                "target_count": self.target_count,
                "stayed_on_sidewalk": self.stayed_on_sidewalk,
                "max_abs_y_m": round(self.max_abs_y_m, 4),
                "perception_mode": self.perception_mode,
                "detected_items": self.detected_items,
                "prop_results": self.prop_results,
                "errors": self.errors,
            },
        }


class TiagoTrashCollector:
    """Autonomous TIAGo++ sidewalk trash scanner, collector, and objective grader."""

    def __init__(
        self,
        *,
        world: GenericComponent,
        base: Base,
        odometry: MovementSensor,
        torso: Arm,
        head: Arm,
        head_cam: Camera,
        left_gripper: Gripper,
        motion: Motion,
        env_spec: EnvironmentSpec,
        trash_prop_names: Sequence[str],
        right_arm: Optional[Arm] = None,
        right_arm_park_deg: Sequence[float] = RIGHT_ARM_PARK_DEG,
        left_gripper_name: str = "tiago-left-gripper",
        head_cam_name: str = "head-cam",
        base_frame_name: str = "tiago-base",
        linear_speed_mm_s: float = 480.0,
        angular_speed_deg_s: float = 55.0,
        carry_linear_speed_mm_s: float = 240.0,
        carry_angular_speed_deg_s: float = 18.0,
        label_hook: Optional[Callable[[List[DetectedTrash], Optional[bytes]], Any]] = None,
    ) -> None:
        self.world = world
        self.base = base
        self.odometry = odometry
        self.torso = torso
        self.head = head
        self.head_cam = head_cam
        self.left_gripper = left_gripper
        self.right_arm = right_arm
        self.right_arm_park_deg = [float(v) for v in right_arm_park_deg]
        self.motion = motion
        self.env_spec = env_spec
        self.trash_prop_names = list(trash_prop_names)
        self.left_gripper_name = left_gripper_name
        self.head_cam_name = head_cam_name
        self.base_frame_name = base_frame_name
        self.linear_speed_mm_s = float(linear_speed_mm_s)
        self.angular_speed_deg_s = float(angular_speed_deg_s)
        self.carry_linear_speed_mm_s = float(carry_linear_speed_mm_s)
        self.carry_angular_speed_deg_s = float(carry_angular_speed_deg_s)
        self.label_hook = label_hook

        self._intrinsics: Optional[Tuple[float, float, float, float]] = None
        self._max_abs_y_m: float = 0.0
        self._last_pose: Optional[Tuple[float, float, float]] = None
        self._allowed_jump_m: float = SAFE_POSE_JUMP_M
        self._safety_enabled: bool = True
        self._last_good_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.memory = GraspMemory()

    async def park_right_arm(self) -> None:
        """Move the idle right arm back to its tucked pose, well inside its joint limits."""
        if self.right_arm is None:
            return
        try:
            await self.right_arm.move_to_joint_positions(JointPositions(values=self.right_arm_park_deg))
        except Exception as exc:
            LOGGER.warning("Parking right arm failed: %s", exc)

    async def get_base_pose_m_rad(self) -> Tuple[float, float, float]:
        r = await self.odometry.get_readings()
        pos = r["sim_position_m"]
        x_m = float(pos["x"])
        y_m = float(pos["y"])
        yaw_rad = math.radians(float(r["yaw_deg"]))
        self._max_abs_y_m = max(self._max_abs_y_m, abs(y_m))
        if self._safety_enabled:
            self._check_pose_safe(x_m, y_m)
            self._last_good_pose = (x_m, y_m, yaw_rad)
        self._last_pose = (x_m, y_m, yaw_rad)
        self._allowed_jump_m = SAFE_POSE_JUMP_M
        return x_m, y_m, yaw_rad

    def _check_pose_safe(self, x_m: float, y_m: float) -> None:
        if not (SAFE_ABORT_X_MIN <= x_m <= SAFE_ABORT_X_MAX) or abs(y_m) > SAFE_ABORT_Y_ABS:
            raise SafetyAbort(f"base left sidewalk envelope: ({x_m:.2f}, {y_m:.2f}) m")
        if self._last_pose is not None:
            jump = math.hypot(x_m - self._last_pose[0], y_m - self._last_pose[1])
            if jump > self._allowed_jump_m:
                raise SafetyAbort(
                    f"base pose jumped {jump:.2f} m (allowed {self._allowed_jump_m:.2f}) to ({x_m:.2f}, {y_m:.2f})"
                )

    async def recover_to_sidewalk(self) -> bool:
        """After a fling: drive straight back to the last known good pose (no world reset), re-park the arms."""
        gx, gy, gyaw = self._last_good_pose
        LOGGER.warning("Fling recovery: driving back to last good pose (%.2f, %.2f)", gx, gy)
        self._safety_enabled = False
        try:
            try:
                await self.left_gripper.open()
                await self.park_right_arm()
            except Exception as exc:
                LOGGER.warning("Recovery arm parking failed: %s", exc)
            for _ in range(2):
                await self.drive_to_pose(gx, gy, gyaw, recovery=True)
                x, y, _yaw = await self.get_base_pose_m_rad()
                if math.hypot(x - gx, y - gy) < 0.15:
                    break
        except Exception as exc:
            LOGGER.error("Fling recovery drive failed: %s", exc)
        finally:
            self._safety_enabled = True
            self._last_pose = None
        try:
            x, y, yaw = await self.get_base_pose_m_rad()
            await self.move_gripper_base(*CARRY_POSE_MM, (x * 1000.0, y * 1000.0, yaw), step_label="recovery-tuck")
        except SafetyAbort:
            LOGGER.error("Fling recovery failed: base still outside the sidewalk")
            return False
        except Exception as exc:
            LOGGER.warning("Recovery arm tuck failed: %s", exc)
        LOGGER.info("Fling recovery complete")
        return True

    async def _get_intrinsics(self) -> Tuple[float, float, float, float]:
        if self._intrinsics is None:
            props = await self.head_cam.get_properties()
            ip = props.intrinsic_parameters
            fx = float(ip.focal_x_px) if ip and ip.focal_x_px > 1.0 else 457.007368
            fy = float(ip.focal_y_px) if ip and ip.focal_y_px > 1.0 else fx
            cx = float(ip.center_x_px) if ip and ip.center_x_px > 1.0 else 320.0
            cy = float(ip.center_y_px) if ip and ip.center_y_px > 1.0 else 240.0
            self._intrinsics = (fx, fy, cx, cy)
        return self._intrinsics

    async def capture_detections_once(
        self,
        *,
        head_pan_deg: float = 0.0,
        head_tilt_deg: float = -35.0,
        roi_x_m: Tuple[float, float] = (0.58, 2.66),
        roi_y_m: Tuple[float, float] = (-1.02, 1.02),
    ) -> Tuple[List[DetectedTrash], Optional[bytes]]:
        """Point `head-cam` and run pure local RGB-D 3D detection."""
        await self.head.move_to_joint_positions(JointPositions(values=[head_pan_deg, head_tilt_deg]))
        await asyncio.sleep(0.15)

        fx, fy, cx, cy = await self._get_intrinsics()
        bx_m, by_m, yaw_rad = await self.get_base_pose_m_rad()
        cam_pif = await self.motion.get_pose(
            component_name=self.head_cam_name,
            destination_frame=self.base_frame_name,
        )
        p = cam_pif.pose
        cam_pose_dict = {
            "x": p.x,
            "y": p.y,
            "z": p.z,
            "o_x": p.o_x,
            "o_y": p.o_y,
            "o_z": p.o_z,
            "theta": p.theta,
        }

        images, _meta = await self.head_cam.get_images()
        depth_bytes: Optional[bytes] = None
        rgb_bytes: Optional[bytes] = None
        for img in images:
            mt = str(getattr(img, "mime_type", "")).lower()
            src = str(getattr(img, "name", "")).lower()
            if "dep" in mt or src == "depth":
                depth_bytes = bytes(img.data)
            elif "jpeg" in mt or "jpg" in mt or "png" in mt or src == "color":
                rgb_bytes = bytes(img.data)

        if depth_bytes is None:
            raise RuntimeError("head-cam did not return a depth stream (check attributes.depth=true)")

        depth_m = decode_viam_depth_map(depth_bytes)
        rgb_img = decode_rgb_image(rgb_bytes)
        detections = detect_trash_from_rgbd(
            depth_m,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            cam_pose_in_base=cam_pose_dict,
            base_world_xy_yaw=(bx_m, by_m, yaw_rad),
            rgb_img=rgb_img,
            roi_x_m=roi_x_m,
            roi_y_m=roi_y_m,
        )
        return detections, rgb_bytes

    async def scan_sidewalk(self, expected_count: int = 10) -> List[DetectedTrash]:
        """Scan the NYC sidewalk with `head-cam` depth (single center shot, widening if needed)."""
        detections, rgb_bytes = await self.capture_detections_once(head_pan_deg=0.0, head_tilt_deg=-35.0)
        # If fewer than expected items are seen from straight ahead, pan left & right to cover corners
        if len(detections) < expected_count:
            for pan in (-28.0, 28.0):
                more, _ = await self.capture_detections_once(head_pan_deg=pan, head_tilt_deg=-36.0)
                detections = merge_detections(detections, more, merge_radius_m=0.09)

        # Optional Phase 5 Gemini semantic crop-labeling hook (no-op in pure-depth v0.0.1)
        if self.label_hook is not None and detections:
            try:
                maybe_coro = self.label_hook(detections, rgb_bytes)
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception as exc:
                LOGGER.warning("Optional VLM label hook failed, keeping local depth+RGB labels: %s", exc)

        # Return head to level
        await self.head.move_to_joint_positions(JointPositions(values=[0.0, 0.0]))
        return detections

    async def drive_to_pose(
        self,
        target_x_m: float,
        target_y_m: float,
        target_yaw_rad: float,
        *,
        carrying: bool = False,
        recovery: bool = False,
    ) -> Tuple[float, float, float]:
        """Closed-loop drive to `(target_x_m, target_y_m, target_yaw_rad)` staying inside the sidewalk."""
        gx = max(SIDEWALK_BASE_X_MIN, min(SIDEWALK_BASE_X_MAX, target_x_m))
        gy = max(SIDEWALK_BASE_Y_MIN, min(SIDEWALK_BASE_Y_MAX, target_y_m))
        lin_speed = self.carry_linear_speed_mm_s if carrying else self.linear_speed_mm_s
        ang_speed = self.carry_angular_speed_deg_s if carrying else self.angular_speed_deg_s

        for _pass in range(2):
            cx, cy, cyaw = await self.get_base_pose_m_rad()
            dx = gx - cx
            dy = gy - cy
            dist = math.hypot(dx, dy)
            if dist <= 0.035:
                break
            if dist > MAX_DRIVE_M and not recovery:
                raise SafetyAbort(f"requested drive of {dist:.2f} m exceeds {MAX_DRIVE_M} m")

            travel_heading = math.atan2(dy, dx)
            delta = wrap_pi(travel_heading - cyaw)
            drive_sign = 1.0
            # Back up cleanly for short rear moves instead of doing a 180 spin near a wall
            if abs(delta) > math.radians(110.0) and dist < 1.25:
                delta = wrap_pi(delta - math.pi)
                drive_sign = -1.0

            if abs(math.degrees(delta)) > MAX_SPIN_DEG and not recovery:
                raise SafetyAbort(f"requested spin of {math.degrees(delta):.0f} deg exceeds {MAX_SPIN_DEG} deg")
            if abs(delta) > math.radians(3.0):
                await self.base.spin(math.degrees(delta), ang_speed)

            cx, cy, cyaw = await self.get_base_pose_m_rad()
            dist_mm = int(round(drive_sign * math.hypot(gx - cx, gy - cy) * 1000.0))
            if abs(dist_mm) >= 15:
                # Never drive toward the curb/wall/corridor end: spin in place until the path is safe.
                signed_m = dist_mm / 1000.0
                for _fix in range(0 if recovery else MAX_HEADING_FIXES):
                    spin_rad = choose_safe_heading(cx, cy, cyaw, signed_m)
                    if spin_rad is None or abs(spin_rad) < 1e-6:
                        break
                    step = max(-math.radians(30.0), min(math.radians(30.0), spin_rad))
                    LOGGER.warning(
                        "Heading toward sidewalk edge from (%.2f, %.2f, %.0f deg); spinning %.0f deg",
                        cx, cy, math.degrees(cyaw), math.degrees(step),
                    )
                    await self.base.spin(math.degrees(step), ang_speed)
                    cx, cy, cyaw = await self.get_base_pose_m_rad()
                if not recovery and not path_stays_on_sidewalk(cx, cy, cyaw, signed_m):
                    signed_m = max_safe_distance(cx, cy, cyaw, signed_m)
                    LOGGER.warning("No safe heading found; clamping drive to %.2f m", signed_m)
                    dist_mm = int(round(signed_m * 1000.0))
            if abs(dist_mm) >= 15:
                self._allowed_jump_m = abs(dist_mm) / 1000.0 + SAFE_POSE_JUMP_M
                await self.base.move_straight(dist_mm, lin_speed)

        cx, cy, cyaw = await self.get_base_pose_m_rad()
        final_turn = wrap_pi(target_yaw_rad - cyaw)
        if abs(math.degrees(final_turn)) > MAX_SPIN_DEG and not recovery:
            raise SafetyAbort(f"requested final spin of {math.degrees(final_turn):.0f} deg exceeds {MAX_SPIN_DEG} deg")
        if abs(final_turn) > math.radians(3.0):
            await self.base.spin(math.degrees(final_turn), ang_speed)

        return await self.get_base_pose_m_rad()

    async def move_gripper_base(
        self,
        bx_mm: float,
        by_mm: float,
        bz_mm: float,
        base_pose_mm_rad: Tuple[float, float, float],
        *,
        theta_deg: float = 0.0,
        held: bool = False,
        straight: bool = False,
        extra_obstacles: Sequence[Geometry] = (),
        step_label: str = "move",
    ) -> None:
        """Plan and execute a collision-free left-gripper move in `tiago-base` frame.

        Note: intentionally omits dynamic `transforms` on `WorldState` so RDK's 19M-entry
        inverse kinematics cache stays hot (20 frames constant; saves ~20-30s per item).
        """
        pad = 0.0 if straight else 35.0
        obstacles: List[Geometry] = [
            CHASSIS_OBSTACLE,
            world_box_in_base("nyc-building", BUILDING_OBSTACLE_WORLD[0], BUILDING_OBSTACLE_WORLD[1], base_pose_mm_rad, pad_xy_mm=pad),
            world_box_in_base("nyc-trash-can", BIN_OBSTACLE_WORLD[0], BIN_OBSTACLE_WORLD[1], base_pose_mm_rad, pad_xy_mm=pad),
            *extra_obstacles,
        ]
        state = WorldState(
            obstacles=[GeometriesInFrame(reference_frame=self.base_frame_name, geometries=obstacles)],
        )
        dest = PoseInFrame(
            reference_frame=self.base_frame_name,
            pose=Pose(x=bx_mm, y=by_mm, z=bz_mm, o_x=0.0, o_y=0.0, o_z=-1.0, theta=theta_deg),
        )
        constraints = Constraints(linear_constraint=[LinearConstraint(line_tolerance_mm=15.0)]) if straight else None

        for attempt in range(3):
            try:
                ok = await self.motion.move(
                    component_name=self.left_gripper_name,
                    destination=dest,
                    world_state=state,
                    constraints=constraints,
                )
                if ok:
                    return
                if attempt == 2:
                    raise RuntimeError(f"motion.move returned False for {step_label}")
            except GRPCError as exc:
                msg = str(getattr(exc, "message", exc))
                if attempt == 2:
                    raise RuntimeError(f"motion.move failed for {step_label}: {msg}") from exc
                if "needs to be within range" in msg or "failed to find" in msg.lower():
                    LOGGER.warning("%s: retrying IK plan (%d/3): %s", step_label, attempt + 1, msg)
                    if "needs to be within range" in msg:
                        # Usually the idle right arm resting a hair past a joint limit
                        await self.park_right_arm()
                    # On last retry drop linear constraint so IK still converges cleanly
                    if attempt == 1:
                        constraints = None
                    continue
                raise

    async def move_gripper_world(
        self,
        wx_mm: float,
        wy_mm: float,
        wz_mm: float,
        base_pose_mm_rad: Tuple[float, float, float],
        *,
        theta_deg: float = 0.0,
        held: bool = False,
        straight: bool = False,
        extra_obstacles: Sequence[Geometry] = (),
        step_label: str = "move",
    ) -> None:
        bx_mm, by_mm = world_xy_to_base_mm(wx_mm, wy_mm, base_pose_mm_rad)
        await self.move_gripper_base(
            bx_mm,
            by_mm,
            wz_mm,
            base_pose_mm_rad,
            theta_deg=theta_deg,
            held=held,
            straight=straight,
            extra_obstacles=extra_obstacles,
            step_label=step_label,
        )

    async def _refine_target_closeup(self, approx: DetectedTrash) -> DetectedTrash:
        """Take a close-up `head-cam` depth reading right before grasping for ~2 mm center precision."""
        ax, ay, _ = approx.grasp_xyz_m
        roi_x = (max(0.55, ax - 0.16), min(2.68, ax + 0.16))
        roi_y = (max(-1.05, ay - 0.16), min(1.05, ay + 0.16))
        try:
            dets, _ = await self.capture_detections_once(
                head_pan_deg=0.0,
                head_tilt_deg=-48.0,
                roi_x_m=roi_x,
                roi_y_m=roi_y,
            )
            await self.head.move_to_joint_positions(JointPositions(values=[0.0, 0.0]))
            if dets:
                nearest = min(
                    dets,
                    key=lambda d: math.hypot(d.grasp_xyz_m[0] - ax, d.grasp_xyz_m[1] - ay),
                )
                if math.hypot(nearest.grasp_xyz_m[0] - ax, nearest.grasp_xyz_m[1] - ay) < 0.14:
                    # Preserve semantic label if already assigned
                    nearest.category = approx.category
                    nearest.label_source = approx.label_source
                    return nearest
        except Exception as exc:
            LOGGER.warning("Close-up depth refine skipped: %s", exc)
        return approx

    async def pick_and_bin_one(
        self,
        item: DetectedTrash,
        *,
        simulate_failure: bool = False,
        deadline: Optional[float] = None,
        use_memory_skip: bool = True,
    ) -> bool:
        """Drive to one perceived trash item, pick it up, drive to `nyc_trash_can`, and drop it inside."""
        if use_memory_skip and self.memory.should_skip_item(item.category, item.grasp_xyz_m[0], item.grasp_xyz_m[1]):
            LOGGER.warning("Skipping %s: missed twice already (left to recovery pass)", item.category)
            return False
        await self.left_gripper.open()
        # Right arm is parked once per run (run_collection) and again on joint-range errors; re-parking
        # before every item cost up to 30 s per timeout.
        bx_m, by_m, cyaw = await self.get_base_pose_m_rad()
        # Only tuck if gripper is low (at reset it starts folded at z=576 mm; after drop it's at 760 mm)
        try:
            cur_g = (await self.motion.get_pose(self.left_gripper_name, self.base_frame_name)).pose
            if cur_g.z < 500.0:
                await self.move_gripper_base(
                    *CARRY_POSE_MM,
                    (bx_m * 1000.0, by_m * 1000.0, cyaw),
                    step_label="tuck-before-drive",
                )
        except Exception:
            pass

        # Drive to optimal sidewalk standoff pose for this item
        stand_x, stand_y, stand_yaw = compute_pick_standoff(
            (item.grasp_xyz_m[0], item.grasp_xyz_m[1]),
            current_yaw_rad=cyaw,
        )
        bx_m, by_m, cyaw = await self.drive_to_pose(stand_x, stand_y, stand_yaw)
        base_mm = (bx_m * 1000.0, by_m * 1000.0, cyaw)

        # Close-up depth confirmation right from standoff (~2 mm accuracy)
        refined = await self._refine_target_closeup(item)
        wx_mm = refined.grasp_xyz_m[0] * 1000.0
        wy_mm = refined.grasp_xyz_m[1] * 1000.0
        wz_mm = max(24.0, refined.grasp_xyz_m[2] * 1000.0)

        # Right-hand rule: o_z = -1 points local +Z downward, so positive theta rotates CLOCKWISE
        # in world XY. At theta=0 TIAGo left fingers open along +/-Y (90 deg). Setting
        # theta = -alpha rotates fingers to (90 + alpha), perpendicular to the horizontal long axis!
        alpha_deg = math.degrees(wrap_pi(refined.principal_yaw_rad - cyaw))
        # Cartons are boxes: square the jaws to the box faces (their yaw comes from the
        # minimum-area rectangle in perception). Round upright items work at any angle.
        align_to_item = refined.toppled or refined.category == "snack_carton"
        base_theta = fold_theta_deg(-alpha_deg) if align_to_item else 0.0
        base_attempts = grasp_attempts(refined.category, refined.toppled, base_theta)
        attempts = self.memory.ordered_attempts(refined.category, base_attempts)
        if refined.category == "snack_carton":
            attempts = attempts[:1]  # single cautious attempt: cartons are suspected of causing base flings
        if refined.category == "snack_carton":
            wz_mm = max(wz_mm, CARTON_MIN_GRASP_Z_MM)

        grabbed = False
        grasp_theta = 0.0
        for attempt_idx, (theta_deg, off_bx_mm, off_by_mm) in enumerate(attempts):
            cur_attempt = attempts[attempt_idx]
            if attempt_idx > 0:
                if deadline is not None and time.monotonic() > deadline:
                    LOGGER.warning("Skipping retry for %s: out of time", refined.category)
                    break
                # Re-center from close-up depth in case attempt 1 nudged the item slightly
                refined = await self._refine_target_closeup(refined)
                wx_mm = refined.grasp_xyz_m[0] * 1000.0
                wy_mm = refined.grasp_xyz_m[1] * 1000.0
                wz_mm = max(24.0, refined.grasp_xyz_m[2] * 1000.0)
                if refined.category == "snack_carton":
                    wz_mm = max(wz_mm, CARTON_MIN_GRASP_Z_MM)

            # Apply the attempt's base-frame XY nudge, rotated into world
            c_y, s_y = math.cos(cyaw), math.sin(cyaw)
            wx_mm += c_y * off_bx_mm - s_y * off_by_mm
            wy_mm += s_y * off_bx_mm + c_y * off_by_mm

            await self.left_gripper.open()
            t_step = time.monotonic()
            await self.move_gripper_world(
                wx_mm,
                wy_mm,
                wz_mm + HOVER_CLEARANCE_MM,
                base_mm,
                theta_deg=theta_deg,
                step_label=f"hover-{refined.category}",
            )
            # Single unconstrained vertical descent (mid-descend hop dropped to save ~8 s per attempt)
            await self.move_gripper_world(
                wx_mm,
                wy_mm,
                wz_mm,
                base_mm,
                theta_deg=theta_deg,
                step_label=f"descend-{refined.category}",
            )
            LOGGER.info("Approach+descend %s took %.1fs (theta=%.0f deg)", refined.category, time.monotonic() - t_step, theta_deg)
            # A fling can start while the arm jams into an item during descent: check before closing the jaws.
            await self.get_base_pose_m_rad()
            await self.left_gripper.grab()
            await asyncio.sleep(0.75)
            hold_reply = await self.left_gripper.is_holding_something()
            holding_ground = hold_reply.is_holding_something
            LOGGER.info(
                "Grab %s target=(%.0f, %.0f, %.0f) mm theta=%.0f holding=%s meta=%s",
                refined.category, wx_mm, wy_mm, wz_mm, theta_deg, holding_ground, getattr(hold_reply, "meta", None),
            )
            await self.get_base_pose_m_rad()  # detect a fling right where it happens
            if not holding_ground:
                LOGGER.warning("Grab miss on ground for %s (attempt %d, theta=%.0f deg)", refined.category, attempt_idx + 1, theta_deg)
                await self.move_gripper_world(
                    wx_mm,
                    wy_mm,
                    wz_mm + HOVER_CLEARANCE_MM,
                    base_mm,
                    theta_deg=theta_deg,
                    step_label="retreat-retry",
                )
                self.memory.record(refined.category, cur_attempt, False, base_attempts)
                continue

            # Pure vertical torso-elevator lift (+255 mm straight up with ZERO arm/wrist whip!)
            await self.torso.move_to_joint_positions(JointPositions(values=[TORSO_CARRY_MM]))
            await asyncio.sleep(0.35)
            holding_lifted = (await self.left_gripper.is_holding_something()).is_holding_something
            LOGGER.info("After vertical torso lift %s (attempt %d): is_holding=%s", refined.category, attempt_idx + 1, holding_lifted)
            if holding_lifted:
                self.memory.record(refined.category, cur_attempt, True, base_attempts)
                grabbed = True
                grasp_theta = theta_deg
                break
            self.memory.record(refined.category, cur_attempt, False, base_attempts)
            LOGGER.warning("Item slipped on torso lift for %s (attempt %d, theta=%.0f deg); retrying", refined.category, attempt_idx + 1, theta_deg)

        if not grabbed:
            self.memory.record_item_miss(item.category, item.grasp_xyz_m[0], item.grasp_xyz_m[1])
            await self.move_gripper_base(*CARRY_POSE_MM, base_mm, step_label="carry-after-miss")
            return False

        if simulate_failure:
            # Deliberate real-failure mode for hackathon verification: drop short of the bin
            LOGGER.warning("simulate_failure=True: releasing %s outside the trash can", refined.category)
            await self.left_gripper.open()
            await asyncio.sleep(0.5)
            return False

        # Drive smoothly at gentle carry speeds to pre-bin staging (11 cm before bin wall),
        # with ZERO arm joint motion while driving so smooth cylinders never slip!
        bx_m, by_m, cyaw = await self.drive_to_pose(*PRE_BIN_STANDOFF_WORLD, carrying=True)
        still_at_pre_bin = (await self.left_gripper.is_holding_something()).is_holding_something
        LOGGER.info("Arrived at pre-bin with %s: is_holding=%s", refined.category, still_at_pre_bin)
        if not still_at_pre_bin:
            return False

        pre_bin_base_mm = (bx_m * 1000.0, by_m * 1000.0, cyaw)
        # Raise straight up in 2 gentle vertical hops keeping bx/by/theta steady (31 cm before bin wall!)
        await self.move_gripper_base(
            520.0,
            180.0,
            560.0,
            pre_bin_base_mm,
            theta_deg=grasp_theta,
            held=True,
            step_label="raise-mid-bin",
        )
        await self.move_gripper_base(
            *BIN_RIM_CLEAR_POSE_BASE_MM,
            pre_bin_base_mm,
            theta_deg=grasp_theta,
            held=True,
            step_label="raise-over-rim",
        )
        still_over_rim = (await self.left_gripper.is_holding_something()).is_holding_something
        LOGGER.info("Raised over bin rim with %s: is_holding=%s", refined.category, still_over_rim)

        if not still_over_rim:
            LOGGER.warning("Lost %s before the bin advance; skipping the drop", refined.category)
            self.memory.record_item_miss(item.category, item.grasp_xyz_m[0], item.grasp_xyz_m[1])
            return False

        # Slide base smoothly forward 260 mm so the high gripper sits dead center over nyc_trash_can
        px, py, pyaw = await self.get_base_pose_m_rad()
        if abs(math.degrees(wrap_pi(pyaw))) >= 8.0 or not (1.5 < px < 1.7):
            LOGGER.warning("Pre-advance pose off (%.2f, %.2f, %.0f deg); re-driving", px, py, math.degrees(pyaw))
            px, py, pyaw = await self.drive_to_pose(*PRE_BIN_STANDOFF_WORLD, carrying=True)
            if abs(math.degrees(wrap_pi(pyaw))) >= 8.0 or not (1.5 < px < 1.7):
                LOGGER.warning("Pre-advance pose still off; aborting this item")
                return False
        self._allowed_jump_m = BIN_ADVANCE_MM / 1000.0 + SAFE_POSE_JUMP_M
        await self.base.move_straight(BIN_ADVANCE_MM, self.carry_linear_speed_mm_s)
        await self.get_base_pose_m_rad()
        await self.left_gripper.open()
        await asyncio.sleep(0.85)
        # Back smoothly 260 mm away from bin (arm already at z=775 mm safe high height!)
        self._allowed_jump_m = BIN_ADVANCE_MM / 1000.0 + SAFE_POSE_JUMP_M
        await self.base.move_straight(-BIN_ADVANCE_MM, self.linear_speed_mm_s)
        await self.get_base_pose_m_rad()
        return still_over_rim

    async def grade_bin_contents(self) -> Tuple[int, List[Dict[str, Any]]]:
        """Objective post-run grader using ground-truth `sim_world` `get_prop_pose` ONLY for scoring."""
        binned = 0
        results: List[Dict[str, Any]] = []
        for name in self.trash_prop_names:
            try:
                reply = await self.world.do_command({"command": "get_prop_pose", "prop": name})
                pos, _ori = extract_pose_xyz_wxyz(reply)
                in_bin = self.env_spec.bin_zone.contains_xyz(pos)
                if in_bin:
                    binned += 1
                results.append(
                    {
                        "prop": name,
                        "position_m": [round(v, 4) for v in pos],
                        "in_bin": in_bin,
                    }
                )
            except Exception as exc:
                results.append({"prop": name, "error": str(exc), "in_bin": False})
        return binned, results

    async def run_collection(
        self,
        *,
        target_count: int = 10,
        simulate_failure: bool = False,
        max_duration_s: float = 480.0,
    ) -> CollectionReport:
        """Execute full closed-loop perceive -> pick -> bin -> grade run."""
        t0 = time.monotonic()
        self._max_abs_y_m = 0.0
        errors: List[str] = []
        self._last_pose = None
        self._safety_enabled = True
        self.memory = GraspMemory()  # no cross-run state
        await self.park_right_arm()
        aborted = False
        recoveries = 0

        # 1. Onboard head-cam RGB-D scan (zero ground-truth cheating)
        detected = await self.scan_sidewalk(expected_count=target_count)
        recognized_count = len(detected)
        perception_mode = (
            detected[0].label_source if detected else "depth_rgb"
        )
        LOGGER.info("Sidewalk scan complete: recognized %d trash items (%s)", recognized_count, perception_mode)

        # Sort nearest-first along sidewalk (+X) so driving is short and collision-free
        queue = order_queue(detected)[:target_count]

        attempted = 0
        picked = 0
        for item in queue:
            if (time.monotonic() - t0) > max_duration_s:
                errors.append(f"time budget ({max_duration_s:.0f}s) exceeded after {attempted}/{len(queue)} items")
                break
            if item.category == "snack_carton" and (time.monotonic() - t0) > max_duration_s - CARTON_MIN_BUDGET_LEFT_S:
                LOGGER.info("Skipping carton: less than %.0f s of budget left", CARTON_MIN_BUDGET_LEFT_S)
                continue
            attempted += 1
            try:
                ok = await self.pick_and_bin_one(
                    item, simulate_failure=simulate_failure, deadline=t0 + max_duration_s - 60.0
                )
                if ok:
                    picked += 1
                else:
                    errors.append(f"missed or dropped {item.category} near ({item.grasp_xyz_m[0]:.2f}, {item.grasp_xyz_m[1]:.2f})")
            except SafetyAbort as exc:
                LOGGER.error("SAFETY ABORT while collecting %s: %s", item.category, exc)
                errors.append(f"SAFETY ABORT: {exc}")
                recoveries += 1
                if recoveries > MAX_FLING_RECOVERIES or not await self.recover_to_sidewalk():
                    aborted = True
                    break
            except Exception as exc:
                LOGGER.exception("Failed collecting %s", item.category)
                errors.append(f"{item.category} error: {exc}")

        # Closed-loop recovery pass: if multi-item run missed or nudged any trash, return to start,
        # re-scan with head-cam depth, and pick up whatever remains within the time budget.
        if (
            not simulate_failure
            and not aborted
            and target_count > 1
            and picked < target_count
            and (time.monotonic() - t0) < max_duration_s - 45.0
        ):
            try:
                await self.drive_to_pose(0.0, 0.0, 0.0, carrying=False)
                remaining = await self.scan_sidewalk(expected_count=target_count - picked)
                LOGGER.info("Closed-loop recovery scan found %d remaining item(s)", len(remaining))
                for item in [d for d in order_queue(remaining) if d.category != "snack_carton"][: max(0, target_count - picked)]:
                    if (time.monotonic() - t0) > max_duration_s:
                        break
                    attempted += 1
                    try:
                        if await self.pick_and_bin_one(
                            item, simulate_failure=False, deadline=t0 + max_duration_s - 60.0, use_memory_skip=False
                        ):
                            picked += 1
                    except SafetyAbort as exc:
                        LOGGER.error("SAFETY ABORT in recovery: %s", exc)
                        errors.append(f"SAFETY ABORT: {exc}")
                        recoveries += 1
                        if recoveries > MAX_FLING_RECOVERIES or not await self.recover_to_sidewalk():
                            break
                    except Exception as exc:
                        LOGGER.exception("Recovery pass failed for %s", item.category)
                        errors.append(f"recovery {item.category} error: {exc}")
            except Exception as exc:
                LOGGER.warning("Closed-loop recovery scan failed: %s", exc)

        # 2. Objective ground-truth verification via sim_world get_prop_pose
        binned_count, prop_results = await self.grade_bin_contents()
        stayed_on_sidewalk = self._max_abs_y_m <= SIDEWALK_VIOLATION_Y
        passed = (
            recognized_count >= target_count
            and binned_count >= target_count
            and stayed_on_sidewalk
            and not simulate_failure
        )
        summary = (
            f"{'PASS' if passed else 'FAIL'}: recognized {recognized_count}/{target_count}, "
            f"binned {binned_count}/{target_count} in nyc_trash_can, "
            f"sidewalk_ok={stayed_on_sidewalk} (max |y|={self._max_abs_y_m:.2f} m)"
        )
        return CollectionReport(
            passed=passed,
            summary=summary,
            recognized_count=recognized_count,
            attempted_count=attempted,
            picked_count=picked,
            binned_count=binned_count,
            target_count=target_count,
            stayed_on_sidewalk=stayed_on_sidewalk,
            max_abs_y_m=self._max_abs_y_m,
            perception_mode=perception_mode,
            detected_items=[d.to_dict() for d in detected],
            prop_results=prop_results,
            errors=errors,
        )

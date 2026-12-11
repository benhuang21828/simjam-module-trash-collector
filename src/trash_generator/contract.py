"""Shared Team Interface Contract between Trash Assets, Environment, and TIAGo++ Control.

This contract decouples trash generation from the final environment layout:
- Robot teammate owns `GripperLimits` (locked to TIAGo++'s 90 mm parallel gripper).
- Environment teammate owns `SpawnZone`s, `KeepoutZone`s, and `BinZone`.
- Trash asset teammate owns `TrashItemSpec`s (and validates every item against `GripperLimits`).

All linear units in this contract are **meters** in the Isaac Sim `world` frame (Z-up),
matching `sim-world` `set_prop_pose` / `get_prop_pose`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GripperLimits:
    """Verified physical grasp envelope for the robot gripper (meters, kg)."""

    name: str
    max_jaw_opening_m: float
    min_grasp_width_m: float
    max_grasp_width_m: float
    min_height_m: float
    max_height_m: float
    min_mass_kg: float
    max_mass_kg: float
    recommended_friction: float = 1.5


# Verified from viam-labs/example-isaac-simulations/examples/tiago-pick/tiago-pick.json:
# left/right finger open_position = 0.045 m each (90 mm total jaw gap);
# verified grasp prop = 40 mm cube, 0.05 kg, static/dynamic friction = 1.5.
TIAGO_GRIPPER_LIMITS = GripperLimits(
    name="tiago_parallel_gripper",
    max_jaw_opening_m=0.090,
    min_grasp_width_m=0.035,
    max_grasp_width_m=0.065,
    min_height_m=0.040,
    max_height_m=0.175,
    min_mass_kg=0.040,
    max_mass_kg=0.150,
    recommended_friction=1.5,
)


@dataclass(frozen=True)
class SpawnZone:
    """Axis-aligned rectangular surface where trash items are allowed to spawn (meters)."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_surface: float = 0.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError(f"SpawnZone '{self.name}' must have x_max > x_min and y_max > y_min.")
        if self.weight <= 0.0:
            raise ValueError(f"SpawnZone '{self.name}' weight must be > 0.")

    @property
    def area_m2(self) -> float:
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)


@dataclass(frozen=True)
class KeepoutZone:
    """2D XY exclusion box (walls, obstacles, bin footprint, TIAGo start footprint)."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def contains_xy(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        return (
            (self.x_min - margin_m) <= x <= (self.x_max + margin_m)
            and (self.y_min - margin_m) <= y <= (self.y_max + margin_m)
        )


@dataclass(frozen=True)
class BinZone:
    """3D drop-off / collection zone used for BOTH auto-recycling and PASS/FAIL checks."""

    center_xyz: Tuple[float, float, float]
    size_xyz: Tuple[float, float, float]
    name: str = "trash_bin"

    def contains_xyz(self, pos_xyz: Sequence[float]) -> bool:
        x, y, z = float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])
        cx, cy, cz = self.center_xyz
        sx, sy, sz = self.size_xyz
        return (
            abs(x - cx) <= sx / 2.0
            and abs(y - cy) <= sy / 2.0
            and abs(z - cz) <= sz / 2.0
        )

    def to_keepout(self, margin_m: float = 0.15) -> KeepoutZone:
        cx, cy, _ = self.center_xyz
        sx, sy, _ = self.size_xyz
        return KeepoutZone(
            name=f"{self.name}_footprint",
            x_min=cx - sx / 2.0 - margin_m,
            x_max=cx + sx / 2.0 + margin_m,
            y_min=cy - sy / 2.0 - margin_m,
            y_max=cy + sy / 2.0 + margin_m,
        )

    def to_spawner_despawn_dict(self) -> Dict[str, Any]:
        return {
            "center": [round(v, 4) for v in self.center_xyz],
            "size": [round(v, 4) for v in self.size_xyz],
        }


@dataclass(frozen=True)
class TrashItemSpec:
    """Metadata describing one pooled trash prop registered in Isaac Sim."""

    prop_name: str
    category: str  # soda_can | water_bottle | coffee_cup | snack_carton | paper_ball
    size_xyz_m: Tuple[float, float, float]
    mass_kg: float
    color_rgb: Tuple[float, float, float]
    friction: float = 1.5
    usd_filename: Optional[str] = None
    collider: Optional[Dict[str, Any]] = None
    park_position_xyz: Tuple[float, float, float] = (50.0, 0.0, 0.10)

    @property
    def half_height_m(self) -> float:
        return self.size_xyz_m[2] / 2.0

    @property
    def grasp_width_m(self) -> float:
        """Smallest horizontal dimension presented to parallel gripper jaws."""
        return min(self.size_xyz_m[0], self.size_xyz_m[1])

    @property
    def footprint_radius_m(self) -> float:
        return 0.5 * math.hypot(self.size_xyz_m[0], self.size_xyz_m[1])

    def validate_graspable(self, limits: GripperLimits = TIAGO_GRIPPER_LIMITS) -> None:
        w = self.grasp_width_m
        h = self.size_xyz_m[2]
        if not (limits.min_grasp_width_m <= w <= limits.max_grasp_width_m):
            raise ValueError(
                f"Prop '{self.prop_name}' ({self.category}) grasp width {w*1000:.1f} mm is outside "
                f"{limits.name} safe range [{limits.min_grasp_width_m*1000:.0f}, "
                f"{limits.max_grasp_width_m*1000:.0f}] mm (max opening {limits.max_jaw_opening_m*1000:.0f} mm)."
            )
        if not (limits.min_height_m <= h <= limits.max_height_m):
            raise ValueError(
                f"Prop '{self.prop_name}' height {h*1000:.1f} mm is outside "
                f"[{limits.min_height_m*1000:.0f}, {limits.max_height_m*1000:.0f}] mm."
            )
        if not (limits.min_mass_kg <= self.mass_kg <= limits.max_mass_kg):
            raise ValueError(
                f"Prop '{self.prop_name}' mass {self.mass_kg:.3f} kg is outside "
                f"[{limits.min_mass_kg:.3f}, {limits.max_mass_kg:.3f}] kg."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrashItemSpec":
        return cls(
            prop_name=str(data["prop_name"]),
            category=str(data["category"]),
            size_xyz_m=tuple(float(v) for v in data["size_xyz_m"]),  # type: ignore[arg-type]
            mass_kg=float(data["mass_kg"]),
            color_rgb=tuple(float(v) for v in data["color_rgb"]),  # type: ignore[arg-type]
            friction=float(data.get("friction", 1.5)),
            usd_filename=data.get("usd_filename"),
            collider=data.get("collider"),
            park_position_xyz=tuple(float(v) for v in data.get("park_position_xyz", (50.0, 0.0, 0.10))),  # type: ignore[arg-type]
        )


@dataclass
class EnvironmentSpec:
    """Environment geometry contract pluggable once the scene layout is finalized."""

    spawn_zones: List[SpawnZone]
    keepout_zones: List[KeepoutZone] = field(default_factory=list)
    bin_zone: BinZone = field(default_factory=lambda: BinZone(center_xyz=(2.0, 0.0, 0.30), size_xyz=(0.60, 0.60, 0.60)))
    min_spacing_m: float = 0.28
    drop_clearance_m: float = 0.004
    oob_z_min_m: float = -0.50

    def all_keepouts(self) -> List[KeepoutZone]:
        return [*self.keepout_zones, self.bin_zone.to_keepout(margin_m=0.15)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spawn_zones": [asdict(z) for z in self.spawn_zones],
            "keepout_zones": [asdict(k) for k in self.keepout_zones],
            "bin_zone": asdict(self.bin_zone),
            "min_spacing_m": self.min_spacing_m,
            "drop_clearance_m": self.drop_clearance_m,
            "oob_z_min_m": self.oob_z_min_m,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EnvironmentSpec":
        return cls(
            spawn_zones=[SpawnZone(**z) for z in data["spawn_zones"]],
            keepout_zones=[KeepoutZone(**k) for k in data.get("keepout_zones", [])],
            bin_zone=BinZone(
                center_xyz=tuple(float(v) for v in data["bin_zone"]["center_xyz"]),  # type: ignore[arg-type]
                size_xyz=tuple(float(v) for v in data["bin_zone"]["size_xyz"]),  # type: ignore[arg-type]
                name=str(data["bin_zone"].get("name", "trash_bin")),
            ),
            min_spacing_m=float(data.get("min_spacing_m", 0.28)),
            drop_clearance_m=float(data.get("drop_clearance_m", 0.004)),
            oob_z_min_m=float(data.get("oob_z_min_m", -0.50)),
        )

    @classmethod
    def nyc_sidewalk(cls) -> "EnvironmentSpec":
        """NYC sidewalk + street + brick storefront + open-top corner trash can layout.

        Matches `trash_generator/configs/sim_world_nyc_attrs.json` & live `trash-collector`:
        - Sidewalk surface: x in [-1.0, 4.4] m, y in [-1.2, +1.2] m, z = 0.0 m
        - Building facade:  y <= -1.2 m (solid Manhattan brick storefront)
        - Street asphalt:   y >= +1.2 m, z = -0.12 m (12 cm curb drop; scene-cam views from street)
        - TIAGo++ start:    (0.0, 0.0, 0.0) on sidewalk
        - NYC Trash Can:    open-top hollow bin centered at (3.00, +0.65), rim height 0.60 m
        """
        return cls(
            spawn_zones=[
                SpawnZone(
                    name="nyc_sidewalk",
                    x_min=0.65,
                    x_max=2.55,
                    y_min=-0.85,
                    y_max=0.85,
                    z_surface=0.0,
                    weight=1.0,
                ),
            ],
            keepout_zones=[
                KeepoutZone(name="tiago_start_footprint", x_min=-0.55, x_max=0.55, y_min=-0.55, y_max=0.55),
            ],
            bin_zone=BinZone(
                center_xyz=(3.00, 0.65, 0.32),
                size_xyz=(0.44, 0.44, 0.58),
                name="nyc_trash_can",
            ),
            min_spacing_m=0.30,
        )

    @classmethod
    def default_open_room(cls) -> "EnvironmentSpec":
        """Default 3.6m x 3.6m open-floor test layout (keeps TIAGo spawn at origin clear)."""
        return cls(
            spawn_zones=[
                SpawnZone(name="main_floor", x_min=-1.8, x_max=1.8, y_min=-1.8, y_max=1.8, z_surface=0.0, weight=1.0),
            ],
            keepout_zones=[
                KeepoutZone(name="tiago_start_footprint", x_min=-0.55, x_max=0.55, y_min=-0.55, y_max=0.55),
            ],
            bin_zone=BinZone(center_xyz=(1.75, 0.0, 0.30), size_xyz=(0.55, 0.55, 0.60), name="trash_bin"),
            min_spacing_m=0.30,
        )

    @classmethod
    def default_tiago_table_and_floor(cls) -> "EnvironmentSpec":
        """Multi-surface example matching `tiago-pick` table height (0.45 m) + surrounding floor."""
        return cls(
            spawn_zones=[
                SpawnZone(name="low_table", x_min=-0.32, x_max=0.32, y_min=2.45, y_max=2.82, z_surface=0.45, weight=2.0),
                SpawnZone(name="room_floor", x_min=-1.8, x_max=1.8, y_min=-1.6, y_max=1.8, z_surface=0.0, weight=1.0),
            ],
            keepout_zones=[
                KeepoutZone(name="tiago_start_footprint", x_min=-0.55, x_max=0.55, y_min=-0.55, y_max=0.55),
            ],
            bin_zone=BinZone(center_xyz=(-2.55, 1.30, 0.85), size_xyz=(0.50, 0.70, 0.40), name="trash_bin"),
            min_spacing_m=0.22,
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "EnvironmentSpec":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

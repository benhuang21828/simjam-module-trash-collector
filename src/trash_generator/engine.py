"""Pooled, Recycled Unlimited Synthetic Trash Generation Engine for Viam Isaac Sim.

Why a pre-authored pool + recycle architecture?
  NVIDIA Isaac Sim invalidates live PhysX views if physics USD attributes (scale, mass,
  friction, colliders) are edited while playing, and loading brand-new USD files mid-run
  stalls shader compilation. By pre-authoring N props once (either via Tier 1
  `viam-labs:isaac-sim:spawner` or Tier 2 `sim-world` USD `props`) and teleporting/recycling
  them with `set_prop_pose` & `park_props`, this engine provides an **unlimited continuous
  stream** of randomized trash with:
  - Zero mid-episode PhysX resets or GPU stalls
  - 100% deterministic seeded reset (`reset(seed=...)`) for hackathon judging
  - Collision-free placement honoring `SpawnZone`s, `KeepoutZone`s, and `min_spacing_m`
  - Built-in `BinZone` collection tracking + Viam Motion `WorldState` obstacle generation
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from .contract import EnvironmentSpec, SpawnZone, TrashItemSpec


class DoCommandResource(Protocol):
    """Minimal protocol satisfied by Viam `Generic` (sim-world) and `Sensor` (spawner) clients."""

    async def do_command(self, command: Mapping[str, Any], **kwargs: Any) -> Mapping[str, Any]: ...


@dataclass
class ActiveTrashItem:
    """Runtime record of a currently live trash prop in the scene."""

    spec: TrashItemSpec
    spawn_zone: str
    spawn_position_xyz: Tuple[float, float, float]
    spawn_yaw_rad: float
    spawn_seq: int
    toppled: bool = False


def yaw_to_wxyz(yaw_rad: float) -> List[float]:
    """Convert a Z-axis yaw angle (radians) to Isaac Sim `[w, x, y, z]` quaternion."""
    half = 0.5 * yaw_rad
    return [round(math.cos(half), 6), 0.0, 0.0, round(math.sin(half), 6)]


def horizontal_yaw_to_wxyz(yaw_rad: float) -> List[float]:
    """Convert a horizontal toppled heading `yaw_rad` to Isaac Sim `[w, x, y, z]` quaternion.

    Applies a +90 deg pitch about local Y (laying local +Z onto +X), then rotates around
    world +Z by `yaw_rad`, so the prop's local +Z axis points along `(cos(yaw), sin(yaw), 0)`.
    """
    half = 0.5 * yaw_rad
    c = math.cos(half)
    s = math.sin(half)
    inv_sqrt2 = math.sqrt(0.5)
    return [
        round(c * inv_sqrt2, 6),
        round(-s * inv_sqrt2, 6),
        round(c * inv_sqrt2, 6),
        round(s * inv_sqrt2, 6),
    ]


def extract_pose_xyz_wxyz(reply: Mapping[str, Any]) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    """Parse `sim-world` `get_prop_pose` response across wrapper formats."""
    pose_obj = reply.get("pose", reply)
    pos = pose_obj["position"]
    ori = pose_obj.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])),
    )


def _quat_wxyz_to_ov_deg(wxyz: Sequence[float]) -> Tuple[float, float, float, float]:
    """Convert a unit quaternion `[w, x, y, z]` into Viam orientation vector `(ox, oy, oz, theta_deg)`."""
    w, x, y, z = (float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3]))
    # Viam orientation vector describes where the +Z axis points plus spin theta around it.
    # For small/upright yaw rotations `[cos(a/2), 0, 0, sin(a/2)]`, +Z stays (0, 0, 1) and theta = yaw.
    oz_x = 2.0 * (x * z + w * y)
    oz_y = 2.0 * (y * z - w * x)
    oz_z = 1.0 - 2.0 * (x * x + y * y)
    norm = math.sqrt(oz_x * oz_x + oz_y * oz_y + oz_z * oz_z)
    if norm > 1e-9:
        oz_x, oz_y, oz_z = oz_x / norm, oz_y / norm, oz_z / norm
    else:
        oz_x, oz_y, oz_z = 0.0, 0.0, 1.0
    yaw_deg = math.degrees(2.0 * math.atan2(z, w))
    return oz_x, oz_y, oz_z, yaw_deg


class TrashGenerator:
    """Manages an unlimited stream of randomized trash props on Viam Isaac Sim.

    Supports two backends transparently:
    1. **USD/Cube Pool mode (`spawner=None`):** Uses `pool_specs` pre-declared in
       `sim-world` `attributes.props` and parks/teleports them via `park_props` + `set_prop_pose`.
    2. **Built-in Spawner mode (`spawner=<Sensor>`):** Calls `spawner.do_command({"command": "spawn", "force": True})`
       and immediately scatters each spawned prop across `env_spec.spawn_zones` via `set_prop_pose`.
    """

    def __init__(
        self,
        world: DoCommandResource,
        env_spec: EnvironmentSpec,
        pool_specs: Optional[Sequence[TrashItemSpec]] = None,
        spawner: Optional[DoCommandResource] = None,
        seed: int = 42,
        topple_categories: Sequence[str] = ("soda_can", "water_bottle"),
        topple_probability: float = 0.5,
    ) -> None:
        if spawner is None and not pool_specs:
            raise ValueError("Provide either `pool_specs` (USD/cube pool mode) or `spawner` (Isaac spawner mode).")

        self.world = world
        self.env_spec = env_spec
        self.spawner = spawner
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self.topple_categories = frozenset(topple_categories)
        self.topple_probability = float(topple_probability)
        self._category_spawn_counts: Dict[str, int] = {}
        self._category_topple_parity: Dict[str, int] = {}

        self._specs_by_name: Dict[str, TrashItemSpec] = {spec.prop_name: spec for spec in (pool_specs or [])}
        self._free_pool: Deque[str] = deque(spec.prop_name for spec in (pool_specs or []))
        self._active: Dict[str, ActiveTrashItem] = {}

        self.total_spawned: int = 0
        self.collected_count: int = 0
        self.recycled_oob_count: int = 0
        self.collected_history: List[Dict[str, Any]] = []

    @property
    def mode(self) -> str:
        return "spawner" if self.spawner is not None else "usd_pool"

    @property
    def active_items(self) -> Dict[str, ActiveTrashItem]:
        return dict(self._active)

    @property
    def free_pool_count(self) -> int:
        return len(self._free_pool)

    async def reset(
        self,
        *,
        seed: Optional[int] = None,
        initial_count: int = 5,
        reset_world: bool = False,
    ) -> Dict[str, Any]:
        """Deterministically reset pool state, park all props, and scatter an initial batch."""
        if seed is not None:
            self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self._active.clear()
        self._category_spawn_counts.clear()
        self._category_topple_parity.clear()
        self.total_spawned = 0
        self.collected_count = 0
        self.recycled_oob_count = 0
        self.collected_history.clear()

        if reset_world:
            await self.world.do_command({"command": "reset"})

        if self.spawner is not None:
            await self.spawner.do_command({"command": "pause"})
            await self.spawner.do_command({"command": "clear"})
        else:
            all_names = list(self._specs_by_name.keys())
            self._free_pool = deque(all_names)
            if all_names:
                await self.world.do_command({"command": "park_props", "props": all_names})

        spawned = await self.spawn_batch(initial_count)
        return {
            "reset": True,
            "mode": self.mode,
            "seed": self._seed,
            "spawned_count": len(spawned),
            "active_props": [item.spec.prop_name for item in spawned],
        }

    def _pick_spawn_zone(self) -> SpawnZone:
        zones = self.env_spec.spawn_zones
        weights = [z.weight * z.area_m2 for z in zones]
        return self._rng.choices(zones, weights=weights, k=1)[0]

    def _should_topple(self, category: str) -> bool:
        if category not in self.topple_categories or self.topple_probability <= 0.0:
            return False
        if self.topple_probability >= 1.0:
            return True
        if math.isclose(self.topple_probability, 0.5):
            if category not in self._category_topple_parity:
                self._category_topple_parity[category] = self._rng.randint(0, 1)
            idx = self._category_spawn_counts.get(category, 0)
            self._category_spawn_counts[category] = idx + 1
            return (idx % 2) == self._category_topple_parity[category]
        return self._rng.random() < self.topple_probability

    def _sample_collision_free_xy(
        self,
        spec: TrashItemSpec,
        existing_xy: Sequence[Tuple[float, float]],
        max_attempts: int = 80,
        toppled: bool = False,
    ) -> Tuple[SpawnZone, float, float]:
        keepouts = self.env_spec.all_keepouts()
        footprint_r = max(spec.footprint_radius_m, spec.half_height_m) if toppled else spec.footprint_radius_m
        edge_pad = footprint_r + 0.02
        min_dist_sq = self.env_spec.min_spacing_m ** 2

        for _ in range(max_attempts):
            zone = self._pick_spawn_zone()
            x_lo = zone.x_min + edge_pad
            x_hi = zone.x_max - edge_pad
            y_lo = zone.y_min + edge_pad
            y_hi = zone.y_max - edge_pad
            if x_hi <= x_lo or y_hi <= y_lo:
                x_lo, x_hi = zone.x_min, zone.x_max
                y_lo, y_hi = zone.y_min, zone.y_max

            x = self._rng.uniform(x_lo, x_hi)
            y = self._rng.uniform(y_lo, y_hi)

            if any(ko.contains_xy(x, y, margin_m=edge_pad) for ko in keepouts):
                continue
            if any((x - ox) ** 2 + (y - oy) ** 2 < min_dist_sq for ox, oy in existing_xy):
                continue
            return zone, x, y

        raise RuntimeError(
            f"Could not find a collision-free spawn pose for '{spec.prop_name}' after {max_attempts} attempts. "
            "Check that spawn_zones are larger than keepout_zones and min_spacing_m."
        )

    async def _acquire_next_spec(self) -> Optional[TrashItemSpec]:
        if self.spawner is not None:
            resp = await self.spawner.do_command({"command": "spawn", "force": True})
            prop_name = resp.get("spawned")
            if not prop_name:
                return None
            # Read exact randomized parcel dimensions & class from spawner
            parcels_resp = await self.spawner.do_command({"command": "get_parcels"})
            parcel_info = next(
                (p for p in parcels_resp.get("parcels", []) if p.get("name") == prop_name),
                None,
            )
            if parcel_info is not None:
                raw_size = parcel_info.get("size", [0.05, 0.05, 0.10])
                size_xyz = (
                    (float(raw_size), float(raw_size), float(raw_size))
                    if isinstance(raw_size, (int, float))
                    else (float(raw_size[0]), float(raw_size[1]), float(raw_size[2]))
                )
                spec = TrashItemSpec(
                    prop_name=str(prop_name),
                    category=str(parcel_info.get("class", "trash")),
                    size_xyz_m=size_xyz,
                    mass_kg=float(parcel_info.get("mass_kg", 0.08)),
                    color_rgb=(0.8, 0.4, 0.2),
                )
            else:
                spec = TrashItemSpec(
                    prop_name=str(prop_name),
                    category="trash",
                    size_xyz_m=(0.05, 0.05, 0.10),
                    mass_kg=0.08,
                    color_rgb=(0.8, 0.4, 0.2),
                )
            self._specs_by_name[spec.prop_name] = spec
            return spec

        if not self._free_pool:
            return None
        # Choose a deterministic random slot from the available pool so categories stay mixed
        idx = self._rng.randrange(len(self._free_pool))
        self._free_pool.rotate(-idx)
        name = self._free_pool.popleft()
        return self._specs_by_name[name]

    async def spawn_one(self) -> Optional[ActiveTrashItem]:
        """Acquire one free trash prop from the pool and place it collision-free in the environment."""
        spec = await self._acquire_next_spec()
        if spec is None:
            return None

        toppled = self._should_topple(spec.category)
        existing_xy = [(item.spawn_position_xyz[0], item.spawn_position_xyz[1]) for item in self._active.values()]
        zone, x, y = self._sample_collision_free_xy(spec, existing_xy, toppled=toppled)
        if toppled:
            rest_half_z = min(spec.size_xyz_m[0], spec.size_xyz_m[1]) / 2.0
            clearance = min(self.env_spec.drop_clearance_m, 0.002)
            yaw = self._rng.uniform(-math.pi, math.pi)
            ori_wxyz = horizontal_yaw_to_wxyz(yaw)
        else:
            rest_half_z = spec.half_height_m
            clearance = self.env_spec.drop_clearance_m
            yaw = self._rng.uniform(-math.pi, math.pi)
            ori_wxyz = yaw_to_wxyz(yaw)
        z = zone.z_surface + rest_half_z + clearance
        pos = (round(x, 4), round(y, 4), round(z, 4))

        await self.world.do_command(
            {
                "command": "set_prop_pose",
                "prop": spec.prop_name,
                "position": list(pos),
                "orientation_wxyz": ori_wxyz,
            }
        )

        self.total_spawned += 1
        active = ActiveTrashItem(
            spec=spec,
            spawn_zone=zone.name,
            spawn_position_xyz=pos,
            spawn_yaw_rad=yaw,
            spawn_seq=self.total_spawned,
            toppled=toppled,
        )
        self._active[spec.prop_name] = active
        return active

    async def spawn_batch(self, count: int) -> List[ActiveTrashItem]:
        """Spawn up to `count` randomized trash props (stops early if pool is full)."""
        spawned: List[ActiveTrashItem] = []
        for _ in range(max(0, int(count))):
            item = await self.spawn_one()
            if item is None:
                break
            spawned.append(item)
        return spawned

    async def get_live_trash_poses(self) -> List[Dict[str, Any]]:
        """Query live world poses for all active trash props via `sim-world` `get_prop_pose`."""
        live: List[Dict[str, Any]] = []
        for name, item in list(self._active.items()):
            reply = await self.world.do_command({"command": "get_prop_pose", "prop": name})
            pos, ori = extract_pose_xyz_wxyz(reply)
            live.append(
                {
                    "prop_name": name,
                    "category": item.spec.category,
                    "size_xyz_m": list(item.spec.size_xyz_m),
                    "position_xyz": list(pos),
                    "orientation_wxyz": list(ori),
                    "in_bin": self.env_spec.bin_zone.contains_xyz(pos),
                    "out_of_bounds": pos[2] < self.env_spec.oob_z_min_m,
                }
            )
        return live

    async def recycle_and_replenish(self, target_active_count: Optional[int] = None) -> Dict[str, Any]:
        """Check active trash poses, recycle collected/OOB items, and replenish up to `target_active_count`.

        This is what creates an **unlimited supply** of trash from a fixed-size Isaac Sim pool.
        """
        collected_now: List[str] = []
        oob_now: List[str] = []

        for name, item in list(self._active.items()):
            reply = await self.world.do_command({"command": "get_prop_pose", "prop": name})
            pos, _ori = extract_pose_xyz_wxyz(reply)
            if self.env_spec.bin_zone.contains_xyz(pos):
                collected_now.append(name)
                self.collected_count += 1
                self.collected_history.append(
                    {"prop_name": name, "category": item.spec.category, "spawn_seq": item.spawn_seq}
                )
            elif pos[2] < self.env_spec.oob_z_min_m:
                oob_now.append(name)
                self.recycled_oob_count += 1

        to_park = collected_now + oob_now
        if to_park:
            for name in to_park:
                self._active.pop(name, None)
            if self.spawner is None:
                await self.world.do_command({"command": "park_props", "props": to_park})
                for name in to_park:
                    self._free_pool.append(name)
            else:
                # Spawner automatically reclaims props inside its despawn zone, and `park_props`
                # returns any OOB props cleanly to the park grid.
                await self.world.do_command({"command": "park_props", "props": to_park})

        replenished: List[str] = []
        if target_active_count is not None:
            deficit = max(0, int(target_active_count) - len(self._active))
            new_items = await self.spawn_batch(deficit)
            replenished = [item.spec.prop_name for item in new_items]

        return {
            "collected_now": collected_now,
            "recycled_oob_now": oob_now,
            "replenished": replenished,
            "active_count": len(self._active),
            "collected_total": self.collected_count,
            "total_spawned": self.total_spawned,
        }

    async def build_motion_world_state(self, exclude: Iterable[str] = ()) -> Any:
        """Build a Viam `WorldState` containing live obstacle boxes for all active trash props.

        Per `viam-isaac-sim` docs, props are invisible to Viam's Motion service unless passed
        explicitly in `world_state`. Pass `exclude={target_prop}` when approaching/holding it.
        """
        from viam.proto.common import (
            GeometriesInFrame,
            Geometry,
            Pose,
            RectangularPrism,
            Vector3,
            WorldState,
        )

        excluded = set(exclude)
        geometries = []
        for name, item in self._active.items():
            if name in excluded:
                continue
            reply = await self.world.do_command({"command": "get_prop_pose", "prop": name})
            pos, ori = extract_pose_xyz_wxyz(reply)
            ox, oy, oz, theta_deg = _quat_wxyz_to_ov_deg(ori)
            dx, dy, dz = (v * 1000.0 for v in item.spec.size_xyz_m)
            geometries.append(
                Geometry(
                    label=name,
                    center=Pose(
                        x=pos[0] * 1000.0,
                        y=pos[1] * 1000.0,
                        z=pos[2] * 1000.0,
                        o_x=ox,
                        o_y=oy,
                        o_z=oz,
                        theta=theta_deg,
                    ),
                    box=RectangularPrism(dims_mm=Vector3(x=dx, y=dy, z=dz)),
                )
            )
        return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=geometries)])

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": self._seed,
            "active_count": len(self._active),
            "free_pool_count": self.free_pool_count,
            "total_spawned": self.total_spawned,
            "collected_total": self.collected_count,
            "recycled_oob_total": self.recycled_oob_count,
        }

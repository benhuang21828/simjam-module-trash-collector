"""Offline pytest suite for hackathons:trash-collector-sim."""

from __future__ import annotations

import asyncio
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import pytest

from trash_generator.collector import compute_pick_standoff
from trash_generator.contract import TIAGO_GRIPPER_LIMITS, EnvironmentSpec
from trash_generator.engine import TrashGenerator, horizontal_yaw_to_wxyz
from trash_generator.perception import (
    decode_viam_depth_map,
    detect_trash_from_rgbd,
    merge_detections,
    ov_to_rotation_matrix,
)
from trash_generator.usd_factory import generate_trash_pool_specs


class FakeWorld:
    def __init__(self, specs):
        self.poses: Dict[str, Dict[str, Any]] = {
            s.prop_name: {"position": list(s.park_position_xyz), "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
            for s in specs
        }

    async def do_command(self, command: Mapping[str, Any], **kwargs: Any) -> Mapping[str, Any]:
        cmd = command["command"]
        if cmd == "reset":
            return {"ok": True}
        if cmd == "set_prop_pose":
            self.poses[str(command["prop"])] = {
                "position": [float(v) for v in command["position"]],
                "orientation_wxyz": [float(v) for v in command["orientation_wxyz"]],
            }
            return {"pose": self.poses[str(command["prop"])]}
        if cmd == "get_prop_pose":
            name = str(command["prop"])
            return {"prop": name, "pose": dict(self.poses[name])}
        if cmd == "park_props":
            for n in command["props"]:
                self.poses[str(n)] = {"position": [50.0, 0.0, 0.1], "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]}
            return {"poses": {}}
        raise ValueError(f"Unsupported: {cmd}")


def test_isaac_config_trash_props_have_valid_standoffs() -> None:
    cfg_path = Path(__file__).resolve().parent.parent / "machine-configs" / "isaac.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sim_world = next(c for c in cfg["components"] if c["name"] == "sim_world")
    trash_props = [p for p in sim_world["attributes"]["props"] if p.get("type") == "usd"]
    assert len(trash_props) == 10
    for prop in trash_props:
        bx, by, _yaw = compute_pick_standoff((prop["position"][0], prop["position"][1]))
        assert -0.35 <= bx <= 2.46
        assert -0.74 <= by <= 0.74
        assert not (bx > 2.38 and by > 0.05)


def test_half_cans_and_bottles_toppled_and_unlimited_recycle() -> None:
    async def _run() -> None:
        env = EnvironmentSpec.nyc_sidewalk()
        specs = generate_trash_pool_specs(count=10, seed=42)
        for s in specs:
            s.validate_graspable(TIAGO_GRIPPER_LIMITS)
        world = FakeWorld(specs)
        gen = TrashGenerator(world=world, env_spec=env, pool_specs=specs, seed=42)
        await gen.reset(seed=42, initial_count=10)

        cans = [i for i in gen.active_items.values() if i.spec.category == "soda_can"]
        bottles = [i for i in gen.active_items.values() if i.spec.category == "water_bottle"]
        assert len(cans) == 2 and sum(i.toppled for i in cans) == 1
        assert len(bottles) == 2 and sum(i.toppled for i in bottles) == 1

        # Verify horizontal quaternion aligns local +Z into XY plane
        w, x, y, z = horizontal_yaw_to_wxyz(0.65)
        rz = 1.0 - 2.0 * (x * x + y * y)
        assert abs(rz) < 1e-4

        # Recycle 20 sequential pickups from 10-slot pool
        for _ in range(20):
            target = next(iter(gen.active_items.keys()))
            await world.do_command(
                {
                    "command": "set_prop_pose",
                    "prop": target,
                    "position": list(env.bin_zone.center_xyz),
                    "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
                }
            )
            rep = await gen.recycle_and_replenish(target_active_count=10)
            assert rep["collected_now"] == [target]
            assert rep["active_count"] == 10
        assert gen.collected_count == 20

    asyncio.run(_run())


def test_pure_rgbd_perception_and_merge() -> None:
    h, w = 120, 160
    fx = fy = 120.0
    cx, cy = 80.0, 60.0
    cam_pose = {"x": 270.0, "y": 0.0, "z": 970.0, "oX": 0.819153, "oY": 0.0, "oZ": -0.573576, "theta": -90.0}
    r_cb = ov_to_rotation_matrix(cam_pose["oX"], cam_pose["oY"], cam_pose["oZ"], cam_pose["theta"])
    t_cb = np.array([0.27, 0.0, 0.97])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dirs_w = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1) @ r_cb.T
    t_hit = np.where(dirs_w[..., 2] < -1e-3, -t_cb[2] / dirs_w[..., 2], 0.0)
    depth_m = np.where((t_hit > 0.3) & (t_hit < 4.0), t_hit, 0.0)
    pts_w = t_cb + dirs_w * depth_m[..., None]
    bottle_mask = (np.abs(pts_w[..., 0] - 1.40) < 0.03) & (np.abs(pts_w[..., 1] - 0.20) < 0.03)
    can_mask = (np.abs(pts_w[..., 0] - 1.00) < 0.055) & (np.abs(pts_w[..., 1] + 0.25) < 0.03)
    depth_m = np.where(bottle_mask, (0.15 - t_cb[2]) / dirs_w[..., 2], depth_m)
    depth_m = np.where(can_mask, (0.055 - t_cb[2]) / dirs_w[..., 2], depth_m)

    buf = struct.pack(">8sQQ", b"DEPTHMAP", w, h) + np.clip(depth_m * 1000.0, 0, 65535).astype(">u2").tobytes()
    decoded = decode_viam_depth_map(buf)
    dets = detect_trash_from_rgbd(
        decoded,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        cam_pose_in_base=cam_pose,
        base_world_xy_yaw=(0.0, 0.0, 0.0),
        min_cluster_points=5,
    )
    assert len(dets) == 2
    assert any(d.toppled for d in dets)
    assert len(merge_detections(dets, dets)) == 2


def test_fold_theta_keeps_jaw_yaw_in_half_turn() -> None:
    from trash_generator.collector import fold_theta_deg

    assert fold_theta_deg(0.0) == 0.0
    assert fold_theta_deg(120.0) == -60.0
    assert fold_theta_deg(-100.0) == 80.0
    for t in (-270.0, -135.0, 45.0, 179.0, 300.0):
        assert -90.0 <= fold_theta_deg(t) < 90.0


def test_min_area_rect_yaw_finds_rotated_box_faces() -> None:
    import math

    import numpy as np

    from trash_generator.perception import _min_area_rect_yaw_rad

    # 46 x 56 mm carton footprint rotated by 30 degrees
    xs, ys = np.meshgrid(np.linspace(-0.023, 0.023, 12), np.linspace(-0.028, 0.028, 14))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
    a = math.radians(30.0)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    yaw = math.degrees(_min_area_rect_yaw_rad(pts @ rot.T))
    # Faces repeat every 90 degrees: 30 deg and -60 deg are the same box
    assert min(abs(yaw - 30.0), abs(yaw + 60.0)) <= 1.5


def test_grasp_attempts_policy():
    from trash_generator.collector import RETRY_BACK_OFFSET_MM, grasp_attempts

    cup = grasp_attempts("coffee_cup", False, 33.0)
    assert cup == [(0.0, 0.0, 0.0), (0.0, RETRY_BACK_OFFSET_MM, 0.0)]
    carton = grasp_attempts("snack_carton", False, 33.0)
    assert carton[0] == (33.0, 0.0, 0.0) and carton[1][0] == 33.0 and carton[1][1] != 0.0
    toppled = grasp_attempts("soda_can", True, 10.0)
    assert toppled[1] == (-80.0, 0.0, 0.0)
    assert len(grasp_attempts("soda_can", True, 10.0, max_attempts=1)) == 1


def _bare_collector(readings):
    from trash_generator.collector import TiagoTrashCollector

    class Odo:
        def __init__(self):
            self.seq = list(readings)

        async def get_readings(self):
            x, y, yaw = self.seq.pop(0)
            return {"sim_position_m": {"x": x, "y": y}, "yaw_deg": yaw}

    c = TiagoTrashCollector.__new__(TiagoTrashCollector)
    c.odometry = Odo()
    c._max_abs_y_m = 0.0
    c._last_pose = None
    c._allowed_jump_m = 0.6
    c._safety_enabled = True
    c._last_good_pose = (0.0, 0.0, 0.0)
    return c


def test_safety_abort_on_fling():
    from trash_generator.collector import SafetyAbort

    c = _bare_collector([(1.0, 0.0, 0.0), (-7.65, 45.2, 0.0)])
    asyncio.run(c.get_base_pose_m_rad())
    with pytest.raises(SafetyAbort):
        asyncio.run(c.get_base_pose_m_rad())


def test_safety_abort_on_jump_inside_envelope():
    from trash_generator.collector import SafetyAbort

    c = _bare_collector([(0.0, 0.0, 0.0), (1.8, 0.0, 0.0)])
    asyncio.run(c.get_base_pose_m_rad())
    with pytest.raises(SafetyAbort):
        asyncio.run(c.get_base_pose_m_rad())


def test_allowed_drive_jump_ok():
    c = _bare_collector([(0.0, 0.0, 0.0), (1.2, 0.0, 0.0)])
    asyncio.run(c.get_base_pose_m_rad())
    c._allowed_jump_m = 1.2 + 1.2
    assert asyncio.run(c.get_base_pose_m_rad())[0] == 1.2


def test_order_queue_priority():
    from types import SimpleNamespace as N
    from trash_generator.collector import order_queue

    items = [N(category="snack_carton", grasp_xyz_m=(0.9, 0, 0)), N(category="coffee_cup", grasp_xyz_m=(1.0, 0, 0)),
             N(category="soda_can", grasp_xyz_m=(2.0, 0, 0)), N(category="water_bottle", grasp_xyz_m=(1.2, 0, 0))]
    assert [i.category for i in order_queue(items)] == ["soda_can", "water_bottle", "coffee_cup", "snack_carton"]  # one carton last, nearest bin first


def test_choose_safe_heading_turns_away_from_curb():
    from trash_generator.collector import choose_safe_heading, path_stays_on_sidewalk

    # Near the curb, facing +Y: unsafe, needs a spin that points back into the corridor.
    assert not path_stays_on_sidewalk(1.0, 0.6, math.pi / 2, 0.5)
    d = choose_safe_heading(1.0, 0.6, math.pi / 2, 0.5)
    assert d is not None and d != 0.0
    assert path_stays_on_sidewalk(1.0, 0.6, math.pi / 2 + d, 0.5)
    # Already safe heading needs no spin; unreachable move has no heading.
    assert choose_safe_heading(1.0, 0.0, 0.0, 0.5) == 0.0
    assert choose_safe_heading(1.0, 0.0, 0.0, 9.0) is None


def test_max_safe_distance_clamps():
    from trash_generator.collector import max_safe_distance

    assert max_safe_distance(2.0, 0.0, 0.0, 2.0) < 2.0
    assert max_safe_distance(1.0, 0.0, 0.0, 0.5) == 0.5


def test_abort_envelope_is_wide():
    from trash_generator.collector import SafetyAbort

    c = _bare_collector([(2.8, 0.0, 0.0)])
    assert asyncio.run(c.get_base_pose_m_rad())[0] == 2.8  # edge approach is no longer an abort


def test_grasp_memory():
    from trash_generator.collector import GraspMemory, grasp_attempts

    base = grasp_attempts("coffee_cup", False, 0.0)  # [(0,0,0), (0,-12,0)]
    m = GraspMemory()
    assert m.ordered_attempts("coffee_cup", base) == base
    m.record("coffee_cup", base[1], True, base)
    assert m.ordered_attempts("coffee_cup", base)[0] == base[1]
    m.record("coffee_cup", base[0], False, base)
    m.record("coffee_cup", base[0], False, base)
    assert m.ordered_attempts("coffee_cup", base) == [base[1]]
    assert m.ordered_attempts("soda_can", base) == base  # per category
    assert not m.should_skip_item("coffee_cup", 1.0, 0.3)
    m.record_item_miss("coffee_cup", 1.0, 0.3)
    m.record_item_miss("coffee_cup", 1.01, 0.3)
    assert m.should_skip_item("coffee_cup", 1.0, 0.3)
    assert not m.should_skip_item("coffee_cup", 2.0, 0.3)
    # a fresh memory (new run) forgets everything
    assert GraspMemory().ordered_attempts("coffee_cup", base) == base


def test_order_queue_keeps_single_nearest_carton_last():
    from types import SimpleNamespace as N
    from trash_generator.collector import order_queue

    items = [N(category="snack_carton", grasp_xyz_m=(1.27, 0.25, 0)), N(category="snack_carton", grasp_xyz_m=(0.96, 0.39, 0)),
             N(category="soda_can", grasp_xyz_m=(1.5, 0, 0))]
    out = order_queue(items)
    assert [i.category for i in out] == ["soda_can", "snack_carton"]
    assert out[-1].grasp_xyz_m[0] == 0.96

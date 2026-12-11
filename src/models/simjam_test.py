"""The simjam-test service for TIAGo++ NYC Sidewalk Trash Collector.

Answers the required Sim Jam DoCommands:
    {"command": "reset"}                        -> deterministic scene reset (optional "seed": int)
    {"command": "run"}                          -> full closed-loop perceive + pick + bin + grade
                                                   (optional "target_count": 1..10, "simulate_failure": bool)
    {"command": "status"}                       -> last run result & trash generator metrics

Plus bonus DoCommands for interactive demos & unlimited synthetic trash:
    {"command": "scan"}                         -> run onboard head-cam RGB-D detection only
    {"command": "spawn_more", "count": 3}       -> scatter additional trash from the pool
    {"command": "recycle", "target_active_count": 10} -> recycle binned trash & replenish
    {"command": "list_trash"}                   -> list live ground-truth prop poses
"""

from __future__ import annotations

import time
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.arm import Arm, JointPositions
from viam.components.base import Base
from viam.components.camera import Camera
from viam.components.generic import Generic as GenericComponent
from viam.components.gripper import Gripper
from viam.components.movement_sensor import MovementSensor
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.services.motion import Motion
from viam.utils import ValueTypes, struct_to_dict

from trash_generator.collector import TiagoTrashCollector
from trash_generator.contract import EnvironmentSpec
from trash_generator.engine import TrashGenerator
from trash_generator.usd_factory import generate_trash_pool_specs

LOGGER = getLogger(__name__)

DEFAULT_TRASH_PROPS = [
    "trash_soda_can_00",
    "trash_water_bottle_01",
    "trash_coffee_cup_02",
    "trash_snack_carton_03",
    "trash_paper_ball_04",
    "trash_soda_can_05",
    "trash_water_bottle_06",
    "trash_coffee_cup_07",
    "trash_snack_carton_08",
    "trash_paper_ball_09",
]


class SimJamTest(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "trash-collector-sim"), "simjam-test")

    world: GenericComponent
    base: Base
    odometry: MovementSensor
    torso: Arm
    head: Arm
    head_cam: Camera
    left_gripper: Gripper
    right_arm: Optional[Arm] = None
    motion: Motion
    env_spec: EnvironmentSpec
    generator: TrashGenerator
    collector: TiagoTrashCollector
    default_target_count: int = 10
    default_min_pass_binned: Optional[int] = None
    default_seed: int = 42
    last_result: Optional[Dict[str, Any]] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        world = str(attrs.get("world", "sim_world"))
        base = str(attrs.get("base", "tiago-base"))
        odometry = str(attrs.get("odometry", "odometry"))
        torso = str(attrs.get("torso", "tiago-torso"))
        head = str(attrs.get("head", "tiago-head"))
        head_cam = str(attrs.get("head_cam", "head-cam"))
        left_gripper = str(attrs.get("left_gripper", "tiago-left-gripper"))
        motion = str(attrs.get("motion", "builtin"))

        required = [
            str(GenericComponent.get_resource_name(world)),
            str(Base.get_resource_name(base)),
            str(MovementSensor.get_resource_name(odometry)),
            str(Arm.get_resource_name(torso)),
            str(Arm.get_resource_name(head)),
            str(Camera.get_resource_name(head_cam)),
            str(Gripper.get_resource_name(left_gripper)),
            str(Motion.get_resource_name(motion)),
        ]
        # The right arm is optional: the collector only parks it so motion plans stay valid.
        right_arm = str(attrs.get("right_arm", "tiago-right-arm"))
        return required, [str(Arm.get_resource_name(right_arm))]

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        world_name = str(attrs.get("world", "sim_world"))
        base_name = str(attrs.get("base", "tiago-base"))
        odometry_name = str(attrs.get("odometry", "odometry"))
        torso_name = str(attrs.get("torso", "tiago-torso"))
        head_name = str(attrs.get("head", "tiago-head"))
        head_cam_name = str(attrs.get("head_cam", "head-cam"))
        left_gripper_name = str(attrs.get("left_gripper", "tiago-left-gripper"))
        motion_name = str(attrs.get("motion", "builtin"))
        right_arm_name = str(attrs.get("right_arm", "tiago-right-arm"))

        self.world = dependencies[GenericComponent.get_resource_name(world_name)]  # type: ignore[assignment]
        self.base = dependencies[Base.get_resource_name(base_name)]  # type: ignore[assignment]
        self.odometry = dependencies[MovementSensor.get_resource_name(odometry_name)]  # type: ignore[assignment]
        self.torso = dependencies[Arm.get_resource_name(torso_name)]  # type: ignore[assignment]
        self.head = dependencies[Arm.get_resource_name(head_name)]  # type: ignore[assignment]
        self.head_cam = dependencies[Camera.get_resource_name(head_cam_name)]  # type: ignore[assignment]
        self.left_gripper = dependencies[Gripper.get_resource_name(left_gripper_name)]  # type: ignore[assignment]
        self.motion = dependencies[Motion.get_resource_name(motion_name)]  # type: ignore[assignment]
        self.right_arm = dependencies.get(Arm.get_resource_name(right_arm_name))  # type: ignore[assignment]
        if self.right_arm is None:
            LOGGER.warning("Right arm %r not available; it will not be parked between picks", right_arm_name)

        self.default_target_count = int(attrs.get("target_count", 10))
        raw_min_pass = attrs.get("min_pass_binned")
        self.default_min_pass_binned = int(raw_min_pass) if raw_min_pass is not None else None
        self.default_seed = int(attrs.get("seed", 42))
        prop_names: List[str] = [str(p) for p in attrs.get("trash_props", DEFAULT_TRASH_PROPS)]

        self.env_spec = EnvironmentSpec.nyc_sidewalk()
        pool_specs = generate_trash_pool_specs(count=len(prop_names), seed=42)
        self.generator = TrashGenerator(
            world=self.world,
            env_spec=self.env_spec,
            pool_specs=pool_specs,
            seed=self.default_seed,
            topple_categories=("soda_can", "water_bottle"),
            topple_probability=0.5,
        )
        self.collector = TiagoTrashCollector(
            world=self.world,
            base=self.base,
            odometry=self.odometry,
            torso=self.torso,
            head=self.head,
            head_cam=self.head_cam,
            left_gripper=self.left_gripper,
            motion=self.motion,
            env_spec=self.env_spec,
            trash_prop_names=prop_names,
            left_gripper_name=left_gripper_name,
            head_cam_name=head_cam_name,
            base_frame_name=base_name,
            right_arm=self.right_arm,
        )

    async def reset(self, *, seed: Optional[int] = None, randomize: bool = False) -> Dict[str, Any]:
        """Reset TIAGo++ and all 10 NYC sidewalk trash props deterministically."""
        await self.world.do_command({"command": "reset"})
        await self.left_gripper.open()
        await self.collector.park_right_arm()
        await self.head.move_to_joint_positions(JointPositions(values=[0.0, 0.0]))
        self.last_result = None

        if seed is not None or randomize:
            use_seed = int(seed) if seed is not None else self.default_seed
            res = await self.generator.reset(seed=use_seed, initial_count=self.default_target_count, reset_world=False)
            return {"reset": True, "randomized": True, **res}

        return {"reset": True, "randomized": False, "trash_count": len(self.collector.trash_prop_names)}

    async def run_task(
        self,
        *,
        target_count: Optional[int] = None,
        min_pass_binned: Optional[int] = None,
        simulate_failure: bool = False,
        max_duration_s: float = 480.0,
    ) -> Dict[str, Any]:
        """Execute one full closed-loop sidewalk trash collection attempt and grade it."""
        count = int(target_count) if target_count is not None else self.default_target_count
        req_binned = min_pass_binned if min_pass_binned is not None else self.default_min_pass_binned
        report = await self.collector.run_collection(
            target_count=count,
            min_pass_binned=req_binned,
            simulate_failure=simulate_failure,
            max_duration_s=max_duration_s,
        )
        return report.to_simjam_result()

    async def run(
        self,
        *,
        target_count: Optional[int] = None,
        min_pass_binned: Optional[int] = None,
        simulate_failure: bool = False,
        max_duration_s: float = 480.0,
    ) -> Dict[str, Any]:
        """Run the task once, time it, and store the result for `status`."""
        start = time.monotonic()
        try:
            result = await self.run_task(
                target_count=target_count,
                min_pass_binned=min_pass_binned,
                simulate_failure=simulate_failure,
                max_duration_s=max_duration_s,
            )
        except Exception as exc:
            LOGGER.exception("run_task failed")
            result = {
                "passed": False,
                "summary": f"run_task raised {type(exc).__name__}: {exc}",
                "metrics": {},
            }
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        return result

    async def status(self) -> Dict[str, Any]:
        return self.last_result or {
            "passed": None,
            "summary": "no run yet",
            "metrics": self.generator.get_metrics(),
        }

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> Mapping[str, ValueTypes]:
        cmd = str(command.get("command", "")).lower()
        if cmd == "reset":
            seed = int(command["seed"]) if "seed" in command and command["seed"] is not None else None
            randomize = bool(command.get("randomize", False))
            return await self.reset(seed=seed, randomize=randomize)
        if cmd == "run":
            target_count = (
                int(command["target_count"])
                if "target_count" in command and command["target_count"] is not None
                else None
            )
            min_pass_binned = (
                int(command["min_pass_binned"])
                if "min_pass_binned" in command and command["min_pass_binned"] is not None
                else None
            )
            simulate_failure = bool(command.get("simulate_failure", False))
            max_duration_s = float(command.get("max_duration_s", 480.0))
            return await self.run(
                target_count=target_count,
                min_pass_binned=min_pass_binned,
                simulate_failure=simulate_failure,
                max_duration_s=max_duration_s,
            )
        if cmd == "status":
            return await self.status()
        if cmd == "scan":
            expected = int(command.get("expected_count", self.default_target_count))
            dets = await self.collector.scan_sidewalk(expected_count=expected)
            return {
                "recognized_count": len(dets),
                "items": [d.to_dict() for d in dets],
            }
        if cmd == "spawn_more":
            count = int(command.get("count", 1))
            items = await self.generator.spawn_batch(count)
            return {
                "spawned": [
                    {
                        "prop_name": i.spec.prop_name,
                        "category": i.spec.category,
                        "position": list(i.spawn_position_xyz),
                        "toppled": i.toppled,
                    }
                    for i in items
                ],
                "metrics": self.generator.get_metrics(),
            }
        if cmd == "recycle":
            target = command.get("target_active_count", self.default_target_count)
            return await self.generator.recycle_and_replenish(
                target_active_count=None if target is None else int(target)
            )
        if cmd == "list_trash":
            binned, props = await self.collector.grade_bin_contents()
            return {"binned_count": binned, "props": props}
        raise ValueError(
            f"Unknown command {cmd!r}. Use reset, run, status, scan, spawn_more, recycle, or list_trash."
        )

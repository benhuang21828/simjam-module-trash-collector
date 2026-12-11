"""Zero-dependency procedural OpenUSD ASCII (`.usda`) synthetic trash asset generator.

Generates lightweight (< 5 KB), Isaac-Sim-ready `.usda` props with:
- Exact OpenUSD stage metadata (`metersPerUnit = 1.0`, `upAxis = "Z"`, `defaultPrim = "TrashRoot"`)
- `PhysicsRigidBodyAPI` + `PhysicsMassAPI` on the root prim
- Clean primitive `PhysicsCollisionAPI` + `PhysicsMaterialAPI` (`staticFriction = 1.5`, `dynamicFriction = 1.5`)
- Realistic multi-part `UsdPreviewSurface` visual geometry across 5 trash categories:
  `soda_can`, `water_bottle`, `coffee_cup`, `snack_carton`, `paper_ball`
- Strict validation against `TIAGO_GRIPPER_LIMITS` (width 35-65 mm, mass 0.04-0.15 kg)

Also emits:
- `manifest.json` (loaded directly by `TrashGenerator` in `usd_pool` mode)
- `configs/trash_spawner_snippet.json` (Tier 1 built-in Isaac `spawner`)
- `configs/trash_usd_pool_snippet.json` (Tier 2 `sim-world` `props` + `packages`)
- `configs/environment_contract.example.json` (editable handoff file for environment teammate)
- `scripts/upload_trash_assets.sh` (uploads generated `.usda` files to Viam Registry as a package)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .contract import (
    TIAGO_GRIPPER_LIMITS,
    EnvironmentSpec,
    GripperLimits,
    TrashItemSpec,
)

DEFAULT_HACKATHONS_ORG_ID = "6d6c7293-bc67-43e4-9c8b-31c76aac27d3"

# Curated vibrant color palettes so trash stands out clearly in TIAGo's head-cam & scene-cam
SODA_CAN_PALETTE = [
    (0.84, 0.12, 0.14),  # cola red
    (0.10, 0.36, 0.82),  # blue soda
    (0.12, 0.68, 0.28),  # lime soda
    (0.92, 0.50, 0.08),  # orange soda
    (0.55, 0.18, 0.72),  # grape soda
]
BOTTLE_CAP_PALETTE = [
    (0.10, 0.45, 0.90),
    (0.15, 0.72, 0.35),
    (0.88, 0.18, 0.20),
    (0.95, 0.80, 0.10),
]
CARTON_PALETTE = [
    (0.68, 0.52, 0.34),  # kraft cardboard
    (0.82, 0.68, 0.24),  # cereal yellow
    (0.24, 0.56, 0.76),  # milk/juice carton blue
    (0.80, 0.32, 0.22),  # snack red-brown
]
CUP_SLEEVE_PALETTE = [
    (0.64, 0.48, 0.32),
    (0.16, 0.48, 0.30),
    (0.76, 0.26, 0.22),
]
PAPER_PALETTE = [
    (0.92, 0.90, 0.84),
    (0.86, 0.88, 0.92),
    (0.95, 0.90, 0.72),
]


def _rgb_tuple_str(rgb: Tuple[float, float, float]) -> str:
    return f"({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f})"


def _usd_header(mass_kg: float, friction: float, materials_usda: str, visual_usda: str, collider_usda: str) -> str:
    return f'''#usda 1.0
(
    defaultPrim = "TrashRoot"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "TrashRoot" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    float physics:mass = {mass_kg:.4f}

    def Scope "Looks"
    {{
        def Material "TrashPhysicsMat" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = {friction:.3f}
            float physics:restitution = 0.0
            float physics:staticFriction = {friction:.3f}
        }}
{materials_usda}
    }}

    def Xform "Visual"
    {{
{visual_usda}
    }}

{collider_usda}
}}
'''


def _material_block(name: str, rgb: Tuple[float, float, float], roughness: float = 0.45, metallic: float = 0.0) -> str:
    return f'''
        def Material "{name}"
        {{
            token outputs:surface.connect = </TrashRoot/Looks/{name}/Shader.outputs:surface>

            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = {_rgb_tuple_str(rgb)}
                float inputs:metallic = {metallic:.3f}
                float inputs:roughness = {roughness:.3f}
                token outputs:surface
            }}
        }}'''


def render_trash_usda(spec: TrashItemSpec, rng: random.Random) -> str:
    """Generate a complete OpenUSD ASCII (`.usda`) file string for one `TrashItemSpec`."""
    sx, sy, sz = spec.size_xyz_m
    cat = spec.category

    if cat == "soda_can":
        radius = sx / 2.0
        body_h = sz * 0.88
        rim_h = sz * 0.06
        rim_r = radius * 0.94
        mats = (
            _material_block("LabelMat", spec.color_rgb, roughness=0.30, metallic=0.35)
            + _material_block("AluminumMat", (0.82, 0.84, 0.87), roughness=0.22, metallic=0.85)
        )
        visual = f'''        def Cylinder "CanBody" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {body_h:.5f}
            double radius = {radius:.5f}
            rel material:binding = </TrashRoot/Looks/LabelMat>
        }}

        def Cylinder "TopRim" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {rim_h:.5f}
            double radius = {rim_r:.5f}
            double3 xformOp:translate = (0, 0, {(sz / 2.0 - rim_h / 2.0):.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/AluminumMat>
        }}

        def Cylinder "BottomRim" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {rim_h:.5f}
            double radius = {rim_r:.5f}
            double3 xformOp:translate = (0, 0, {-(sz / 2.0 - rim_h / 2.0):.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/AluminumMat>
        }}'''
        collider = f'''    def Cylinder "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = {sz:.5f}
        double radius = {radius:.5f}
        token visibility = "invisible"
        rel material:binding:physics = </TrashRoot/Looks/TrashPhysicsMat>
    }}'''
        return _usd_header(spec.mass_kg, spec.friction, mats, visual, collider)

    if cat == "water_bottle":
        radius = sx / 2.0
        body_h = sz * 0.68
        shoulder_h = sz * 0.18
        cap_h = sz * 0.14
        cap_r = radius * 0.44
        cap_rgb = rng.choice(BOTTLE_CAP_PALETTE)
        mats = (
            _material_block("PlasticMat", (0.76, 0.89, 0.96), roughness=0.18, metallic=0.05)
            + _material_block("LabelMat", spec.color_rgb, roughness=0.40, metallic=0.0)
            + _material_block("CapMat", cap_rgb, roughness=0.45, metallic=0.0)
        )
        z_body = -sz / 2.0 + body_h / 2.0
        z_shoulder = -sz / 2.0 + body_h + shoulder_h / 2.0
        z_cap = sz / 2.0 - cap_h / 2.0
        visual = f'''        def Cylinder "BottleBody" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {body_h:.5f}
            double radius = {radius:.5f}
            double3 xformOp:translate = (0, 0, {z_body:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/PlasticMat>
        }}

        def Cylinder "BottleLabel" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {(body_h * 0.42):.5f}
            double radius = {(radius * 1.015):.5f}
            double3 xformOp:translate = (0, 0, {z_body:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/LabelMat>
        }}

        def Cone "BottleShoulder" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {shoulder_h:.5f}
            double radius = {radius:.5f}
            double3 xformOp:translate = (0, 0, {z_shoulder:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/PlasticMat>
        }}

        def Cylinder "BottleCap" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {cap_h:.5f}
            double radius = {cap_r:.5f}
            double3 xformOp:translate = (0, 0, {z_cap:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/CapMat>
        }}'''
        collider = f'''    def Cylinder "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = {sz:.5f}
        double radius = {radius:.5f}
        token visibility = "invisible"
        rel material:binding:physics = </TrashRoot/Looks/TrashPhysicsMat>
    }}'''
        return _usd_header(spec.mass_kg, spec.friction, mats, visual, collider)

    if cat == "coffee_cup":
        radius = sx / 2.0
        cup_h = sz * 0.86
        lid_h = sz * 0.14
        mats = (
            _material_block("CupMat", (0.94, 0.93, 0.89), roughness=0.65, metallic=0.0)
            + _material_block("SleeveMat", spec.color_rgb, roughness=0.80, metallic=0.0)
            + _material_block("LidMat", (0.14, 0.14, 0.16), roughness=0.45, metallic=0.05)
        )
        visual = f'''        def Cylinder "CupBody" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {cup_h:.5f}
            double radius = {(radius * 0.92):.5f}
            double3 xformOp:translate = (0, 0, {(-sz / 2.0 + cup_h / 2.0):.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/CupMat>
        }}

        def Cylinder "CupSleeve" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {(cup_h * 0.45):.5f}
            double radius = {(radius * 0.96):.5f}
            double3 xformOp:translate = (0, 0, {(-sz / 2.0 + cup_h * 0.52):.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/SleeveMat>
        }}

        def Cylinder "CupLid" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Z"
            double height = {lid_h:.5f}
            double radius = {radius:.5f}
            double3 xformOp:translate = (0, 0, {(sz / 2.0 - lid_h / 2.0):.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/LidMat>
        }}'''
        collider = f'''    def Cylinder "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = {sz:.5f}
        double radius = {radius:.5f}
        token visibility = "invisible"
        rel material:binding:physics = </TrashRoot/Looks/TrashPhysicsMat>
    }}'''
        return _usd_header(spec.mass_kg, spec.friction, mats, visual, collider)

    if cat == "paper_ball":
        radius = sx / 2.0
        mats = _material_block("PaperMat", spec.color_rgb, roughness=0.90, metallic=0.0)
        lobe_r = radius * 0.74
        off = radius * 0.24
        visual = f'''        def Sphere "Core" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double radius = {(radius * 0.88):.5f}
            rel material:binding = </TrashRoot/Looks/PaperMat>
        }}

        def Sphere "LobeA" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double radius = {lobe_r:.5f}
            double3 xformOp:translate = ({off:.5f}, {off:.5f}, {off * 0.6:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/PaperMat>
        }}

        def Sphere "LobeB" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double radius = {lobe_r:.5f}
            double3 xformOp:translate = ({-off:.5f}, {off * 0.5:.5f}, {-off * 0.5:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/PaperMat>
        }}

        def Sphere "LobeC" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double radius = {lobe_r:.5f}
            double3 xformOp:translate = ({off * 0.3:.5f}, {-off:.5f}, {off * 0.4:.5f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </TrashRoot/Looks/PaperMat>
        }}'''
        collider = f'''    def Sphere "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        double radius = {radius:.5f}
        token visibility = "invisible"
        rel material:binding:physics = </TrashRoot/Looks/TrashPhysicsMat>
    }}'''
        return _usd_header(spec.mass_kg, spec.friction, mats, visual, collider)

    # Default / "snack_carton": rectangular box with colorful stripe
    stripe_rgb = (
        min(1.0, spec.color_rgb[0] * 0.45 + 0.45),
        max(0.05, spec.color_rgb[1] * 0.4),
        max(0.05, spec.color_rgb[2] * 0.4),
    )
    mats = (
        _material_block("CartonMat", spec.color_rgb, roughness=0.78, metallic=0.0)
        + _material_block("StripeMat", stripe_rgb, roughness=0.55, metallic=0.0)
    )
    visual = f'''        def Cube "BoxBody" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double size = 1.0
            double3 xformOp:scale = ({sx:.5f}, {sy:.5f}, {sz:.5f})
            uniform token[] xformOpOrder = ["xformOp:scale"]
            rel material:binding = </TrashRoot/Looks/CartonMat>
        }}

        def Cube "LabelBand" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            double size = 1.0
            double3 xformOp:scale = ({(sx * 1.02):.5f}, {(sy * 1.02):.5f}, {(sz * 0.32):.5f})
            uniform token[] xformOpOrder = ["xformOp:scale"]
            rel material:binding = </TrashRoot/Looks/StripeMat>
        }}'''
    collider = f'''    def Cube "Collider" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        double size = 1.0
        double3 xformOp:scale = ({sx:.5f}, {sy:.5f}, {sz:.5f})
        uniform token[] xformOpOrder = ["xformOp:scale"]
        token visibility = "invisible"
        rel material:binding:physics = </TrashRoot/Looks/TrashPhysicsMat>
    }}'''
    return _usd_header(spec.mass_kg, spec.friction, mats, visual, collider)


def generate_trash_pool_specs(
    count: int = 15,
    seed: int = 42,
    limits: GripperLimits = TIAGO_GRIPPER_LIMITS,
    park_origin_x: float = 50.0,
    park_spacing: float = 0.40,
) -> List[TrashItemSpec]:
    """Generate a balanced, seeded pool of `count` TIAGo-graspable `TrashItemSpec`s."""
    rng = random.Random(int(seed))
    categories = ["soda_can", "water_bottle", "coffee_cup", "snack_carton", "paper_ball"]
    specs: List[TrashItemSpec] = []

    for i in range(int(count)):
        cat = categories[i % len(categories)]
        prop_name = f"trash_{cat}_{i:02d}"
        usd_filename = f"{prop_name}.usda"
        park_x = round(park_origin_x + (i % 5) * park_spacing, 3)
        park_y = round((i // 5) * park_spacing, 3)

        if cat == "soda_can":
            diam = round(rng.uniform(0.052, 0.062), 4)
            height = round(rng.uniform(0.105, 0.125), 4)
            size_xyz = (diam, diam, height)
            mass = round(rng.uniform(0.055, 0.120), 4)
            color = rng.choice(SODA_CAN_PALETTE)
            collider: Dict[str, Any] = {"type": "capsule", "radius": round(diam / 2.0, 4), "length": height}
        elif cat == "water_bottle":
            diam = round(rng.uniform(0.050, 0.060), 4)
            height = round(rng.uniform(0.135, 0.170), 4)
            size_xyz = (diam, diam, height)
            mass = round(rng.uniform(0.065, 0.145), 4)
            color = rng.choice(SODA_CAN_PALETTE)
            collider = {"type": "capsule", "radius": round(diam / 2.0, 4), "length": height}
        elif cat == "coffee_cup":
            diam = round(rng.uniform(0.054, 0.064), 4)
            height = round(rng.uniform(0.095, 0.120), 4)
            size_xyz = (diam, diam, height)
            mass = round(rng.uniform(0.045, 0.095), 4)
            color = rng.choice(CUP_SLEEVE_PALETTE)
            collider = {"type": "capsule", "radius": round(diam / 2.0, 4), "length": height}
        elif cat == "paper_ball":
            diam = round(rng.uniform(0.044, 0.058), 4)
            size_xyz = (diam, diam, diam)
            mass = round(rng.uniform(0.040, 0.065), 4)
            color = rng.choice(PAPER_PALETTE)
            collider = {"type": "sphere", "radius": round(diam / 2.0, 4)}
        else:  # snack_carton
            w = round(rng.uniform(0.042, 0.058), 4)
            d = round(rng.uniform(0.045, 0.064), 4)
            h = round(rng.uniform(0.065, 0.095), 4)
            size_xyz = (w, d, h)
            mass = round(rng.uniform(0.050, 0.130), 4)
            color = rng.choice(CARTON_PALETTE)
            collider = {"type": "box", "size": [w, d, h]}

        park_z = round(size_xyz[2] / 2.0 + 0.005, 4)
        spec = TrashItemSpec(
            prop_name=prop_name,
            category=cat,
            size_xyz_m=size_xyz,
            mass_kg=mass,
            color_rgb=color,
            friction=limits.recommended_friction,
            usd_filename=usd_filename,
            collider=collider,
            park_position_xyz=(park_x, park_y, park_z),
        )
        spec.validate_graspable(limits)
        specs.append(spec)

    return specs


def build_tier1_spawner_snippet(
    env_spec: EnvironmentSpec,
    world_name: str = "sim_world",
    pool_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate Tier 1 ready-to-paste `viam-labs:isaac-sim:spawner` JSON snippet."""
    return {
        "name": "trash-spawner",
        "api": "rdk:component:sensor",
        "model": "viam-labs:isaac-sim:spawner",
        "attributes": {
            "world": world_name,
            "spawn_pose": {"position": [0.0, 0.8, 0.0], "yaw_deg": 0},
            "start_paused": True,
            "pool_size": int(pool_size),
            "seed": int(seed),
            "classes": [
                {
                    "name": "soda_can",
                    "weight": 3,
                    "size_m": [[0.052, 0.062], [0.052, 0.062], [0.105, 0.125]],
                    "mass_kg": [0.055, 0.120],
                    "color": {"min": [0.72, 0.10, 0.12], "max": [0.95, 0.25, 0.25]},
                    "friction": 1.5,
                },
                {
                    "name": "water_bottle",
                    "weight": 2,
                    "size_m": [[0.050, 0.060], [0.050, 0.060], [0.135, 0.170]],
                    "mass_kg": [0.065, 0.145],
                    "color": {"min": [0.12, 0.45, 0.78], "max": [0.35, 0.78, 0.96]},
                    "friction": 1.5,
                },
                {
                    "name": "coffee_cup",
                    "weight": 2,
                    "size_m": [[0.054, 0.064], [0.054, 0.064], [0.095, 0.120]],
                    "mass_kg": [0.045, 0.095],
                    "color": {"min": [0.58, 0.42, 0.28], "max": [0.80, 0.62, 0.44]},
                    "friction": 1.5,
                },
                {
                    "name": "snack_carton",
                    "weight": 2,
                    "size_m": [[0.042, 0.058], [0.045, 0.064], [0.065, 0.095]],
                    "mass_kg": [0.050, 0.130],
                    "color": {"min": [0.60, 0.45, 0.24], "max": [0.85, 0.72, 0.38]},
                    "friction": 1.5,
                },
                {
                    "name": "paper_ball",
                    "weight": 2,
                    "size_m": [0.044, 0.058],
                    "mass_kg": [0.040, 0.065],
                    "color": {"min": [0.82, 0.82, 0.78], "max": [0.96, 0.94, 0.88]},
                    "friction": 1.5,
                },
            ],
            "despawn": [env_spec.bin_zone.to_spawner_despawn_dict()],
        },
    }


def build_tier2_usd_pool_snippet(
    specs: Sequence[TrashItemSpec],
    *,
    org_id: str = DEFAULT_HACKATHONS_ORG_ID,
    package_name: str = "trash-assets",
    package_version: str = "0.0.1",
) -> Dict[str, Any]:
    """Generate Tier 2 `packages` + `sim-world` `attributes.props` JSON snippet for USD trash pool."""
    props = []
    for spec in specs:
        assert spec.usd_filename is not None
        entry: Dict[str, Any] = {
            "name": spec.prop_name,
            "type": "usd",
            "usd_path": f"${{packages.archive.{package_name}}}/{spec.usd_filename}",
            "position": list(spec.park_position_xyz),
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "color": [round(float(c), 3) for c in spec.color_rgb],
            "mass": spec.mass_kg,
            "world_state": True,
        }
        if spec.collider is not None:
            entry["collider"] = spec.collider
        props.append(entry)

    return {
        "packages": [
            {
                "name": package_name,
                "package": f"{org_id}/{package_name}",
                "type": "archive",
                "version": package_version,
            }
        ],
        "sim_world_attributes_props": props,
    }


def generate_asset_bundle(
    output_root: Path,
    *,
    count: int = 15,
    seed: int = 42,
    org_id: str = DEFAULT_HACKATHONS_ORG_ID,
    package_name: str = "trash-assets",
    package_version: str = "0.0.1",
    world_name: str = "sim_world",
) -> Dict[str, Any]:
    """Write procedural `.usda` files, `manifest.json`, Isaac config snippets, and upload helper."""
    assets_dir = output_root / "generated_assets"
    configs_dir = output_root / "configs"
    scripts_dir = output_root / "scripts"
    assets_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir.mkdir(parents=True, exist_ok=True)

    specs = generate_trash_pool_specs(count=count, seed=seed)
    rng = random.Random(int(seed) + 1000)

    written_files: List[str] = []
    for spec in specs:
        assert spec.usd_filename is not None
        usda_text = render_trash_usda(spec, rng)
        out_file = assets_dir / spec.usd_filename
        out_file.write_text(usda_text, encoding="utf-8")
        written_files.append(str(out_file))

    manifest = {
        "seed": seed,
        "count": len(specs),
        "gripper_limits": {
            "name": TIAGO_GRIPPER_LIMITS.name,
            "max_jaw_opening_m": TIAGO_GRIPPER_LIMITS.max_jaw_opening_m,
            "grasp_width_range_m": [TIAGO_GRIPPER_LIMITS.min_grasp_width_m, TIAGO_GRIPPER_LIMITS.max_grasp_width_m],
        },
        "items": [spec.to_dict() for spec in specs],
    }
    (assets_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    env_spec = EnvironmentSpec.nyc_sidewalk()
    env_spec.save_json(configs_dir / "environment_contract.example.json")

    tier1 = build_tier1_spawner_snippet(env_spec, world_name=world_name, pool_size=max(count, 20), seed=seed)
    (configs_dir / "trash_spawner_snippet.json").write_text(json.dumps(tier1, indent=2) + "\n", encoding="utf-8")

    tier2 = build_tier2_usd_pool_snippet(
        specs,
        org_id=org_id,
        package_name=package_name,
        package_version=package_version,
    )
    (configs_dir / "trash_usd_pool_snippet.json").write_text(json.dumps(tier2, indent=2) + "\n", encoding="utf-8")

    upload_script = f"""#!/usr/bin/env bash
set -euo pipefail

# Package and upload generated procedural .usda trash assets to Viam Registry
# (Keeps generated USD assets out of Git per Sim Jam rules.)

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
ASSETS_DIR="${{SCRIPT_DIR}}/../generated_assets"
ORG_ID="${{VIAM_ORG_ID:-{org_id}}}"
PKG_NAME="${{TRASH_PKG_NAME:-{package_name}}}"
PKG_VERSION="${{TRASH_PKG_VERSION:-{package_version}}}"
ARCHIVE_PATH="/tmp/${{PKG_NAME}}-${{PKG_VERSION}}.tar.gz"

echo "Archiving ${{ASSETS_DIR}} -> ${{ARCHIVE_PATH}}..."
tar -czf "${{ARCHIVE_PATH}}" -C "${{ASSETS_DIR}}" .

echo "Uploading ${{ARCHIVE_PATH}} -> ${{ORG_ID}}/${{PKG_NAME}}@${{PKG_VERSION}}..."
viam packages upload \\
  --org-id "${{ORG_ID}}" \\
  --name "${{PKG_NAME}}" \\
  --version "${{PKG_VERSION}}" \\
  --type archive \\
  --path "${{ARCHIVE_PATH}}"

echo "Done! Reference in sim-world props as: \\${{packages.archive.${{PKG_NAME}}}}/<prop>.usda"
"""
    upload_path = scripts_dir / "upload_trash_assets.sh"
    upload_path.write_text(upload_script, encoding="utf-8")
    upload_path.chmod(0o755)

    return {
        "assets_dir": str(assets_dir),
        "configs_dir": str(configs_dir),
        "upload_script": str(upload_path),
        "asset_count": len(written_files),
    }


def load_specs_from_manifest(manifest_path: Path) -> List[TrashItemSpec]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [TrashItemSpec.from_dict(item) for item in data["items"]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate procedural Isaac Sim .usda trash assets and configs.")
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parent), help="Output directory root.")
    parser.add_argument("--count", type=int, default=15, help="Number of pooled trash USD assets to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--org-id", default=DEFAULT_HACKATHONS_ORG_ID, help="Viam organization ID for package config.")
    parser.add_argument("--package-name", default="trash-assets", help="Viam Registry archive package name.")
    parser.add_argument("--package-version", default="0.0.1", help="Viam Registry archive package version.")
    parser.add_argument("--world-name", default="sim_world", help="Viam sim-world component name.")
    args = parser.parse_args()

    result = generate_asset_bundle(
        Path(args.output_root),
        count=args.count,
        seed=args.seed,
        org_id=args.org_id,
        package_name=args.package_name,
        package_version=args.package_version,
        world_name=args.world_name,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

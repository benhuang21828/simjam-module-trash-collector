# TIAGo++ NYC Sidewalk Trash Collector

The official Blooper winner of Sim Jam Hackathon by Viam, built by Bharat Nair, Ben Huang, and Rena Kim. An autonomous PAL Robotics **TIAGo++** mobile manipulator patrols a simulated **NYC sidewalk** (brick storefront on one side, asphalt street with crosswalk on the other, open-top green NYC trash can at the corner), scans for **10 procedural trash props** (soda cans, water bottles, coffee cups, snack cartons, and crumpled paper balls — with half of cans and bottles toppled horizontally on their sides) using its onboard **`head-cam` RGB-D depth sensor**, drives strictly within the sidewalk corridor, picks each item up via Viam's **Motion** service, and drops it inside `nyc_trash_can`. A passing run requires recognizing **all 10** items from onboard perception (zero ground-truth cheating during detection), physically picking up and placing **at least 7/10 (70%)** inside `nyc_trash_can` (verified objectively via `sim_world` `get_prop_pose`), and staying on the sidewalk throughout.

- **Simulator:** NVIDIA Isaac Sim in Viam's cloud (`viam-labs:isaac-sim`)
- **Module:** `hackathons:trash-collector-sim` (service model `hackathons:trash-collector-sim:simjam-test`)
- **Trash Asset Package:** `6d6c7293-bc67-43e4-9c8b-31c76aac27d3/trash-assets@0.0.1` (Viam Registry archive — procedural OpenUSD `.usda` props)
- **Robot URDF Package:** `e497f37c-0f94-45d3-9ed8-abee2497fc07/isaac-tiago-dual-urdf` (public Viam Registry archive)
- **Team:** `trash-collector` — Ben Huang, Rena Kim, Bharat Nair (Viam Robot Hackathon: Sim Jam NYC)
- **Video:** *(recorded at judging table)*

## Demo

![TIAGo++ collecting trash on the NYC sidewalk in Isaac Sim](docs/demo.gif)

*TIAGo++ driving along the NYC sidewalk, picking up trash with its left arm and carrying it toward the bin (`scene-cam` recording of the first ~3 minutes of a run in Viam's cloud Isaac Sim, sped up about 20x).*

---

## Run it (under 5 minutes, zero external API keys)

1. In [app.viam.com](https://app.viam.com), create a new **Cloud Simulation (Isaac Sim)** machine (or open an existing one).
2. Go to the **CONFIGURE** tab → **JSON** view, paste [`machine-configs/isaac.json`](machine-configs/isaac.json), and click **Save**.
   - Everything is pre-wired: `sim_world` (20 NYC sidewalk/street/storefront/bin props + 10 `.usda` trash props), TIAGo++ (`tiago`, `tiago-base`, `tiago-torso`, `tiago-left-arm`, `tiago-right-arm`, `tiago-head`, `tiago-left-gripper`, `tiago-right-gripper`, `odometry`), `head-cam` (`depth: true`), `scene-cam`, `world_state_store`, and the `simjam-test` service.
   - **Zero external API keys are required.** Perception runs 100% locally via `head-cam` metric depth plane subtraction + 3D clustering + PCA yaw estimation + RGB/geometry classification.
3. Click **Start sim** at the top of the machine page.
4. Wait **~60–90 seconds** on first start (until the **LOGS** tab shows `reconfigure` complete and `sim_world` publishing 30 transforms to `world_state_store`, and the machine status turns **ONLINE**).
5. Open the **3D SCENE** tab (or **CONTROL → `scene-cam`** / Quick Test) to watch TIAGo++ on the NYC sidewalk.

---

## Run the task

Open **CONFIGURE** or **CONTROL** → **`simjam-test`** → **DoCommand**, and send:

| Command | What it does | Example return |
| --- | --- | --- |
| `{"command": "reset"}` | Resets TIAGo++ home, opens gripper, restores all 10 trash props (add `"seed": 99` to generate a new deterministic seeded scatter with 50% horizontal cans/bottles) | `{"reset": true, "randomized": false, "trash_count": 10}` |
| `{"command": "run"}` | Executes the full closed-loop perceive → drive → pick → bin → grade task once (optional `"target_count": 1..10` for quick smoke tests, `"min_pass_binned": 7` override, `"simulate_failure": true` to verify real `FAIL` behavior) | `{"passed": true, "summary": "PASS: recognized 10/10, binned 7/10 (pass >= 7) in nyc_trash_can, sidewalk_ok=True (max \|y\|=0.67 m)", "metrics": {...}}` |
| `{"command": "status"}` | Returns the last `run` result (including `run_time_s`, per-item poses, and counts) | Same JSON object as last `run` |
| `{"command": "scan"}` | Runs onboard `head-cam` RGB-D perception only and returns all detected 3D centroids, bounding boxes, toppled flags, PCA yaw, and classes | `{"recognized_count": 10, "items": [...]}` |
| `{"command": "spawn_more", "count": 3}` | Scatters additional synthetic trash props collision-free on the sidewalk from the pool | `{"spawned": [...], "metrics": {...}}` |
| `{"command": "recycle", "target_active_count": 10}` | Reclaims binned/out-of-bounds props back into the pool and replenishes active sidewalk trash for unlimited continuous operation | `{"collected_now": [...], "replenished": [...], ...}` |
| `{"command": "list_trash"}` | Inspects ground-truth prop poses and bin-membership count | `{"binned_count": 10, "props": [...]}` |

### How `PASS` / `FAIL` is decided

Implemented in `run_task` in [`src/models/simjam_test.py`](src/models/simjam_test.py) and [`src/trash_generator/collector.py`](src/trash_generator/collector.py):

1. **Zero-cheating onboard perception:** `head-cam` (`depth: true`) unprojects metric depth (`image/vnd.viam.dep`) into the `world` frame using pinhole intrinsics (`get_properties`), `motion.get_pose("head-cam", "tiago-base")`, and `odometry`. Points above the flat `z = 0` sidewalk (`z ∈ [11 mm, 240 mm]`) inside the sidewalk ROI are clustered in 3D with front-surface depth-bias compensation (~2–12 mm accuracy) and PCA yaw estimation for toppled horizontal cans/bottles.
2. **Closed-loop manipulation:** For each detected item, TIAGo++ drives along the sidewalk (`tiago-base` + `odometry`) to a sidewalk-safe standoff putting the item in the left-arm sweet spot `(bx = 520 mm, by = +180 mm)`, takes a close-up `head-cam` depth confirmation, descends straight down via Viam's `Motion` service (`tiago-torso` + `tiago-left-arm`), aligns jaws across the narrow diameter of toppled cans/bottles (with an automatic +90° retry if `is_holding_something()` is `False`), lifts over the `600 mm` `nyc_trash_can` rim (`z = 770 mm`), and drops inside.
3. **Objective grading:** Only *after* execution finishes does the grader query `sim_world` `get_prop_pose` for all 10 trash props and check `odometry` bounds:
   - `recognized_count >= target_count` (onboard camera detected all 10 targets)
   - `binned_count >= required_binned` (**at least 7/10 (70%)** physically rest inside `nyc_trash_can`: `x ∈ [2.78, 3.22] m`, `y ∈ [0.43, 0.87] m`, `z ∈ [0.02, 0.60] m`; smaller smoke runs require `ceil(0.7 * target_count)`, e.g. `1/1` for `target_count=1`)
   - `stayed_on_sidewalk == True` (`max |y| <= 1.05 m`, clear of the brick storefront at `-1.20 m` and street curb at `+1.20 m`)
   - Any run below 7/10 binned, missed detections, sidewalk boundary violation, or `{"command": "run", "simulate_failure": true}` genuinely returns `passed: false`.

---

## Architecture & Synthetic Unlimited Trash Engine

- [`src/trash_generator/contract.py`](src/trash_generator/contract.py) — Decoupled team interface (`TIAGO_GRIPPER_LIMITS` 90 mm parallel jaw validation, `SpawnZone`, `KeepoutZone`, `BinZone`, `EnvironmentSpec.nyc_sidewalk()`).
- [`src/trash_generator/usd_factory.py`](src/trash_generator/usd_factory.py) — Zero-dependency procedural OpenUSD ASCII (`.usda`) factory generating 5 TIAGo-graspable trash categories (`soda_can`, `water_bottle`, `coffee_cup`, `snack_carton`, `paper_ball`) with `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsCollisionAPI`, `PhysicsMaterialAPI` (`friction = 1.5`), and multi-part `UsdPreviewSurface` materials.
- [`src/trash_generator/engine.py`](src/trash_generator/engine.py) — Pooled recycle-and-replenish engine (`TrashGenerator`) with deterministic seeded collision-free placement and automatic 50% horizontal toppling for cans and bottles.
- [`src/trash_generator/perception.py`](src/trash_generator/perception.py) — Pure-NumPy RGB-D sidewalk plane subtraction, 3D clustering, PCA major-axis yaw, and deterministic local classifier (plus optional zero-shot Gemini Flash crop-labeling hook with automatic zero-key fallback).
- [`src/trash_generator/collector.py`](src/trash_generator/collector.py) — `TiagoTrashCollector` closed-loop base driving with `SafetyAbort` sidewalk/fling guard, per-run `GraspMemory`, Viam Motion IK manipulation, horizontal grasp retry, closed-loop recovery scan, and objective `>= 7/10` grader.

---

## What can go wrong

- **First `motion.move` takes ~30–60 s after sim boot:** RDK builds its 19M-entry inverse kinematics cache once on the first move after startup; subsequent moves run in ~5–12 s each.
- **`sim_world` prop changes require a sim restart:** In `viam-labs:isaac-sim` `0.0.7`, editing `sim_world` `props` or `head-cam` `depth` takes effect after clicking **Stop sim → Start sim**.
- **Idle cloud GPU auto-stop:** Viam cloud simulations auto-stop after 60 minutes of inactivity; click **Start sim** if the machine shows offline.
- **Gripper misses a horizontal bottle on attempt 1:** Built-in `is_holding_something()` feedback automatically retracts, rotates the wrist +90°, and retries once before moving on.

---

## Assets

- **TIAGo++ Dual URDF (`isaac-tiago-dual-urdf`):** PAL Robotics / MuJoCo Menagerie converted URDF, Apache-2.0 license, hosted on Viam Registry (`e497f37c-0f94-45d3-9ed8-abee2497fc07/isaac-tiago-dual-urdf`).
- **NYC Sidewalk Environment:** Built procedurally from native `viam-labs:isaac-sim` primitive cubes in `machine-configs/isaac.json` (no external mesh assets required).
- **Procedural Trash Props (`trash-assets@0.0.1`):** Generated directly by [`src/trash_generator/usd_factory.py`](src/trash_generator/usd_factory.py) (Apache-2.0, < 4 KB per `.usda`) and hosted in Viam Registry (`6d6c7293-bc67-43e4-9c8b-31c76aac27d3/trash-assets`, version `0.0.1`) so no heavy USD files are committed to Git.

---

## Develop

| Do | Command, from this directory |
| --- | --- |
| Run offline unit tests | `PYTHONPATH=src pytest -q` |
| Register the module (once) | `viam module create --name trash-collector-sim --public-namespace hackathons && viam module update` |
| Publish a version | `viam module build start --version 0.0.1 --from-source --wait` |
| Hot reload onto one machine | `viam module reload --part-id <part-id>` |
| Build locally | `./setup.sh && ./build.sh` |

## License

Apache-2.0. See [LICENSE](LICENSE).

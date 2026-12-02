# See-Grasp-Verify
### Language-Guided Robotic Manipulation & Task Verification

An end-to-end robotic manipulation system that translates natural-language instructions into pick-and-place actions for a Franka Panda robot in PyBullet simulation.

The project integrates 3D perception, grasp generation, inverse-kinematics-based motion planning, object manipulation, and independent task verification into a modular robotics pipeline.

[GitHub Repository](https://github.com/18padmaja/see-grasp-verify) | [Latest Milestone: v2.0](https://github.com/18padmaja/see-grasp-verify/tree/v2.0-phase-2)

---

## System Architecture

```text
Natural Language Instruction
             |
             v
     Instruction Parsing
             |
             v
       3D Perception
   (RGB-D + Segmentation)
             |
             v
     Point Cloud Generation
             |
             v
      Grasp Generation
             |
             v
   IK-Based Motion Planning
             |
             v
      Pick-and-Place
             |
             v
     Task Verification
             |
             v
       Results & Logs
```

## Key Features

- **Language-guided manipulation:** Converts natural-language instructions into structured pick-and-place goals.
- **3D perception:** Processes simulated RGB-D data, segmentation masks, and point clouds for object localization.
- **Pose estimation:** Implements centroid-based position estimation and ICP-based point-cloud registration using Open3D.
- **Grasp generation:** Generates rule-based top-down grasp candidates for different object geometries.
- **Motion planning:** Uses inverse kinematics and waypoint-based joint interpolation for robot movement.
- **Task verification:** Evaluates grasping and placement outcomes using simulation-based physical criteria.
- **Benchmarking:** Supports configurable, repeatable evaluation with structured metrics and reports.

## Benchmark Results

**Phase 2 — 20 benchmark episodes**

| Metric | Result |
|---|---:|
| Task success rate | **85%** |
| Object detection success | 100% |
| Grasp success | 100% |
| Mean translation error | 0.40 cm |
| Automated tests | 9 passed |

The benchmark achieved 17 successful tasks out of 20 episodes. Remaining failures were primarily associated with placement verification.

## Development Milestones

| Version | Milestone |
|---|---|
| [v1.0 – Baseline](https://github.com/18padmaja/see-grasp-verify/tree/v1.0-baseline) | Stable simulation and 9 passing tests |
| [v1.1 – Phase 1](https://github.com/18padmaja/see-grasp-verify/tree/v1.1-phase-1) | Stabilized placement for all four objects |
| [v2.0 – Phase 2](https://github.com/18padmaja/see-grasp-verify/tree/v2.0-phase-2) | Stable pick-and-place pipeline with 85% task success |

## Technology Stack

- **Programming:** Python, NumPy
- **Robotics Simulation:** PyBullet, Franka Panda
- **3D Perception:** Open3D, RGB-D processing, point clouds
- **Computer Vision:** OpenCV
- **Planning:** Inverse Kinematics, waypoint-based motion execution
- **Testing & Evaluation:** Pytest, YAML, benchmark scripts
- **Version Control:** Git, GitHub

## Installation

```bash
conda create -n see-grasp-verify python=3.11 -y
conda activate see-grasp-verify
pip install -r requirements.txt
```

## Running the Project

Run unit tests:

```bash
pytest -q
```

Launch the simulation scene:

```bash
python scripts/run_scene.py
```

Capture simulated camera data:

```bash
python scripts/capture_camera.py
```

Run a pick-and-place demonstration:

```bash
python scripts/run_demo.py
```

Run a headless demonstration:

```bash
python scripts/run_demo.py --headless
```

Run the benchmark:

```bash
python scripts/run_benchmark.py --episodes 20 --output results/benchmark_v1
```

Generate the benchmark report:

```bash
python scripts/make_report.py --results results/benchmark_v1
```

## Project Structure

```text
see-grasp-verify/
├── configs/          # YAML configuration files
├── scripts/          # Demo, benchmark and reporting scripts
├── src/
│   ├── perception/   # Segmentation, point clouds and pose estimation
│   ├── grasping/     # Grasp candidate generation
│   ├── planning/     # IK and motion planning
│   ├── language/     # Instruction parsing
│   ├── simulation/  # PyBullet environment
│   ├── verification/# Task verification
│   └── evaluation/  # Performance metrics
├── tests/            # Automated tests
└── results/          # Benchmark outputs
```

## Current Limitations

- Perception uses PyBullet segmentation masks rather than a real-world object detection model.
- Grasp generation currently uses rule-based top-down grasp candidates.
- Motion planning uses IK and waypoint interpolation rather than a full collision-aware trajectory planner.
- The system has not yet been deployed or validated on physical robot hardware.

## Future Development

- Introduce a hardware-independent RGB-D camera interface.
- Integrate real-camera perception and object pose estimation.
- Improve grasp candidate generation and collision-aware motion planning.
- Prepare robot execution interfaces for ROS 2 and MoveIt 2.
- Validate manipulation performance beyond simulation.

---

**Status:** Phase 2 completed — 85% task success across 20 simulation benchmark episodes.

*This project is an ongoing exploration of language-guided robotic manipulation, 3D perception, and reliable autonomous task execution.*

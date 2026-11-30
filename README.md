# See, Grasp, and Verify

Language-guided pick-and-place for a Franka Panda in PyBullet, with independent task verification and a reproducible benchmark.

Pipeline: parse instruction -> segment objects (PyBullet segmentation masks) -> RGB-D point cloud -> grasp candidates -> IK + waypoint motion -> pick and place -> verify -> log.

## Install
```bash
conda create -n see-grasp-verify python=3.11 -y
conda activate see-grasp-verify
pip install -r requirements.txt
```

## Run
```bash
pytest -q                                   # unit tests (simulation tests run headless)
python scripts/run_scene.py                 # GUI scene (add --headless for no window)
python scripts/capture_camera.py            # saves RGB, depth, segmentation to results/camera
python scripts/run_demo.py                  # one full episode, GUI
python scripts/run_demo.py --headless
python scripts/run_benchmark.py --episodes 20 --output results/benchmark_v1
python scripts/make_report.py --results results/benchmark_v1
```
`make test|scene|demo|benchmark|report` are shortcuts.

## Notes and limitations
- Perception uses simulator segmentation masks; Grounding DINO / SAM are not included (CUDA-dependent, plug in via src/perception).
- Pose error metrics: use src/perception/pose_estimation.py (ICP) against ground truth; the demo logs centroid-based position error from the point cloud.
- Grasping is rule-based top-down; the motion planner interpolates IK joint targets with table-collision checks. It is a baseline, not a full planner.
- Success rates are NOT pre-filled. Run the benchmark and report what you measure. Expect failures; they are useful data.
- Not executed on real hardware. Results depend on your PyBullet version.

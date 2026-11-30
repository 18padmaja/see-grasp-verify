import argparse, json
from pathlib import Path
import _path
from src.simulation.environment import SimulationEnvironment
from src.pipeline import run_episode
from src.evaluation.metrics import save_episode

ap = argparse.ArgumentParser()
ap.add_argument("--instruction", default="Pick up the red mug and place it beside the blue box.")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--output", default="results/demo")
a = ap.parse_args()
env = SimulationEnvironment(gui=not a.headless)
try:
    rec = run_episode(env, a.instruction)
    save_episode(Path(a.output) / "episode_0000.json", rec)
    print(json.dumps(rec, indent=2, default=float))
finally:
    env.close()

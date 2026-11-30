import argparse, json, random
from pathlib import Path
import numpy as np
import _path
from tqdm import tqdm
from src.simulation.environment import SimulationEnvironment
from src.pipeline import run_episode
from src.evaluation.metrics import save_episode, episodes_to_dataframe, summarize
from src.utils import load_config


def randomize(env, cfg, rng):
    t = env.config["table"]
    top = t["position"][2] + t["half_extents"][2]
    placed = []
    for n in env.objects:
        for _ in range(200):
            xy = [rng.uniform(*cfg["scene"]["x_range"]), rng.uniform(*cfg["scene"]["y_range"])]
            if all(np.linalg.norm(np.array(xy) - np.array(q)) >= cfg["scene"]["min_object_distance"] for q in placed):
                break
        placed.append(xy)
        env.place_object(n, [xy[0], xy[1], top + env.half_height(n) + 0.005])
    env.settle(300)


ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/benchmark.yaml")
ap.add_argument("--episodes", type=int, default=None)
ap.add_argument("--output", default="results/benchmark_v1")
a = ap.parse_args()
cfg = load_config(a.config)
n_ep = a.episodes or cfg["benchmark"]["episodes"]
rng = random.Random(cfg["benchmark"]["random_seed"])
out = Path(a.output)
out.mkdir(parents=True, exist_ok=True)
env = SimulationEnvironment(gui=cfg["benchmark"]["gui"])
try:
    for i in tqdm(range(n_ep)):
        env.reset_scene()
        randomize(env, cfg, rng)
        t, r = rng.sample(list(env.objects), 2)
        rel = rng.choice(cfg["relations"])
        ins = "Pick up the %s and place it %s the %s." % (t.replace("_", " "), rel, r.replace("_", " "))
        rec = run_episode(env, ins)
        rec["episode"] = i
        save_episode(out / ("episode_%04d.json" % i), rec)
    df = episodes_to_dataframe(out)
    df.to_csv(out / "benchmark.csv", index=False)
    s = summarize(df)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
finally:
    env.close()

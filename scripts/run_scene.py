import argparse
import _path
from src.simulation.environment import SimulationEnvironment

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--steps", type=int, default=0)
a = ap.parse_args()
env = SimulationEnvironment(gui=not a.headless)
print("Objects:", list(env.objects))
try:
    if a.steps:
        env.settle(a.steps)
    else:
        env.run()
except KeyboardInterrupt:
    pass
finally:
    env.close()

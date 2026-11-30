import os
import _path
import cv2
import numpy as np
from src.simulation.environment import SimulationEnvironment

os.makedirs("results/camera", exist_ok=True)
env = SimulationEnvironment(gui=False)
rgb, depth, seg = env.get_camera_data()
cv2.imwrite("results/camera/rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
np.save("results/camera/depth.npy", depth)
np.save("results/camera/segmentation.npy", seg)
cv2.imwrite("results/camera/depth_visual.png", (255 * depth / depth.max()).astype(np.uint8))
print(env.get_object_states())
env.close()

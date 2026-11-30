import numpy as np


def depth_to_pointcloud(depth, fx, fy, cx, cy, mask=None):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    valid = np.isfinite(z) & (z > 0)
    if mask is not None:
        valid &= mask.astype(bool)
    return pts[valid]


def camera_to_world_points(points, cam_to_world):
    pts = np.asarray(points, dtype=np.float64)
    return pts @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]

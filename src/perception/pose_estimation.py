import numpy as np


def centroid_pose(world_points):
    pts = np.asarray(world_points)
    if len(pts) == 0:
        raise ValueError("Empty point cloud")
    return pts.mean(axis=0)


def estimate_pose_icp(source, target, init=None, threshold=0.02):
    import open3d as o3d
    s, t = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    s.points = o3d.utility.Vector3dVector(np.asarray(source, dtype=np.float64))
    t.points = o3d.utility.Vector3dVector(np.asarray(target, dtype=np.float64))
    init = np.eye(4) if init is None else init
    r = o3d.pipelines.registration.registration_icp(
        s, t, threshold, init, o3d.pipelines.registration.TransformationEstimationPointToPoint())
    return {"transformation": np.asarray(r.transformation), "fitness": r.fitness, "rmse": r.inlier_rmse}


def translation_error_cm(est, gt):
    return float(np.linalg.norm(np.asarray(est) - np.asarray(gt)) * 100)


def rotation_error_deg(R_est, R_gt):
    R = np.asarray(R_est) @ np.asarray(R_gt).T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

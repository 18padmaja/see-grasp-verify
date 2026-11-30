
import numpy as np


class ObjectPerception:

    def __init__(self, environment):
        self.env = environment

    def estimate_object_positions(self):

        rgb, depth, seg = self.env.get_camera_data()
        K = self.env.intrinsics()
        camera_to_world = self.env.camera_to_world()

        results = {}

        for name, body_id in self.env.objects.items():

            mask = (seg == body_id)

            if not np.any(mask):
                print(name, "not visible")
                continue

            ys, xs = np.where(mask)
            d = depth[ys, xs]

            valid = np.isfinite(d) & (d > 0)

            ys = ys[valid]
            xs = xs[valid]
            d = d[valid]

            if len(d) < 10:
                print(name, "insufficient valid pixels")
                continue

            camera_points = np.column_stack((
                (xs - K["cx"]) * d / K["fx"],
                -(ys - K["cy"]) * d / K["fy"],
                -d,
                np.ones(len(d))
            ))

            world_points = (camera_to_world @ camera_points.T).T
            world_points = (
                world_points[:, :3] /
                world_points[:, 3:4]
            )

            spec = self.env.specs[name]
            shape = spec["shape"]
            size = spec["size"]

            if shape == "sphere":

                # Least-squares sphere fitting
                M = np.column_stack((
                    2 * world_points,
                    np.ones(len(world_points))
                ))

                rhs = np.sum(world_points ** 2, axis=1)

                solution, *_ = np.linalg.lstsq(
                    M, rhs, rcond=None
                )

                estimated_position = solution[:3]

            else:

                # Median visible surface point
                surface_point = np.median(
                    world_points, axis=0
                )

                if shape == "box":
                    estimated_position = surface_point.copy()
                    estimated_position[2] -= size[2]

                elif shape == "cylinder":
                    estimated_position = surface_point.copy()
                    estimated_position[2] -= size[1] / 2

                else:
                    estimated_position = surface_point

            results[name] = estimated_position

        return results

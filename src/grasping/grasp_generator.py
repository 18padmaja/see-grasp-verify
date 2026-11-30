import numpy as np


class GraspGenerator:
    def generate_grasps(self, position, top_height=0.0):
        x, y, z = position
        return [{"position": [x, y, z + top_height], "yaw": yaw} for yaw in (0.0, np.pi / 2)]

    @staticmethod
    def score_grasp(reachable, collision_free, distance):
        if not reachable or not collision_free:
            return -100.0
        return 10.0 - float(distance)

    @staticmethod
    def select_best_grasp(candidates, scores):
        if not candidates:
            return None
        return candidates[int(np.argmax(scores))]

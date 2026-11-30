import numpy as np


class TaskVerifier:
    def __init__(self, lift_threshold=0.03, tolerance=0.08):
        self.lift_threshold = lift_threshold
        self.tolerance = tolerance

    def verify_pick(self, initial_z, max_z):
        return bool(max_z - initial_z > self.lift_threshold)

    def verify_place(self, final_position, destination):
        return bool(np.linalg.norm(np.asarray(final_position)[:2] - np.asarray(destination)[:2]) < self.tolerance)

    def verify_relation(self, target_pos, ref_pos, relation, min_gap=0.0, max_gap=0.25):
        t, r = np.asarray(target_pos), np.asarray(ref_pos)
        planar = np.linalg.norm(t[:2] - r[:2])
        if relation == "on top of":
            return bool(planar < 0.04 and t[2] > r[2])
        if relation == "beside":
            return bool(min_gap < planar < max_gap and abs(t[2] - r[2]) < 0.06)
        if relation == "in front of":
            return bool(t[0] < r[0] and planar < max_gap)
        return False

    def verify_task(self, picked, final_position, destination, target_pos, ref_pos, relation):
        placed = self.verify_place(final_position, destination)
        rel = self.verify_relation(target_pos, ref_pos, relation)
        return bool(picked and placed and rel)

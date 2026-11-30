import numpy as np


class ObjectSegmenter:
    def segment(self, segmentation, body_id):
        seg = np.asarray(segmentation)
        valid = seg >= 0
        ids = np.where(valid, seg & ((1 << 24) - 1), -1)
        return (ids == body_id).astype(np.uint8)

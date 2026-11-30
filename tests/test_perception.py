import numpy as np
from src.perception.segmentation import ObjectSegmenter
from src.perception.pointcloud import depth_to_pointcloud


def test_segmentation():
    img = np.array([[1, 1, 0], [0, 1, 0], [2, 2, -1]])
    assert ObjectSegmenter().segment(img, 1).sum() == 3


def test_pointcloud():
    assert depth_to_pointcloud(np.ones((10, 10)), 100, 100, 5, 5).shape == (100, 3)

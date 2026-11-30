import numpy as np


def calculate_intrinsics(width=640, height=480, fov=60):
    f = width / (2 * np.tan(np.radians(fov) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])


if __name__ == "__main__":
    print(calculate_intrinsics())

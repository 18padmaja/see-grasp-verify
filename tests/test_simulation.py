import pytest
pytest.importorskip("pybullet")
from src.simulation.environment import SimulationEnvironment


def test_scene_and_camera():
    env = SimulationEnvironment(gui=False)
    try:
        assert len(env.objects) == 5 and len(env.get_object_states()) == 5
        rgb, depth, seg = env.get_camera_data()
        assert rgb.shape == (480, 640, 3) and depth.shape == (480, 640) and seg.shape == (480, 640)
    finally:
        env.close()

from src.grasping.grasp_generator import GraspGenerator
from src.verification.task_verifier import TaskVerifier


def test_grasp_selection():
    g = GraspGenerator()
    c = g.generate_grasps([0.5, 0, 0.7])
    assert g.select_best_grasp(c, [g.score_grasp(False, True, 0), g.score_grasp(True, True, 0.1)]) is c[1]


def test_verifier():
    v = TaskVerifier()
    assert v.verify_pick(0.7, 0.8) and not v.verify_pick(0.7, 0.71)
    assert v.verify_place([0.5, 0, 0.7], [0.52, 0, 0.7])
    assert v.verify_relation([0.6, 0.1, 0.7], [0.6, 0.0, 0.7], "beside")
    assert not v.verify_relation([0.6, 0.0, 0.7], [0.6, 0.0, 0.7], "beside")


def test_metrics():
    import pandas as pd
    from src.evaluation.metrics import summarize
    df = pd.DataFrame([{"detection_success": True, "grasp_success": True, "place_success": True, "task_success": True},
                       {"detection_success": True, "grasp_success": False, "place_success": False, "task_success": False}])
    assert summarize(df)["task_success_rate"] == 0.5

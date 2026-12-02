import time
import numpy as np

from src.language.instruction_parser import parse_instruction, to_object_id
from src.perception.object_perception import ObjectPerception
from src.planning.motion_planner import MotionPlanner
from src.verification.task_verifier import TaskVerifier


def run_episode(env, instruction):

    rec = {
        "instruction": instruction,
        "failure_mode": None,
        "detection_success": False,
        "grasp_success": False,
        "place_success": False,
        "task_success": False
    }

    t0 = time.time()
    planner = MotionPlanner(env)

    verifier = TaskVerifier(
        tolerance=env.config["manipulation"]["place_tolerance"]
    )

    try:
        # 1. Parse the language instruction.
        parsed = parse_instruction(instruction)
        rec.update(parsed)

        target_name = to_object_id(parsed["target"])
        reference_name = to_object_id(parsed["reference"])

        if (
            target_name not in env.objects
            or reference_name not in env.objects
        ):
            rec["failure_mode"] = "WrongObject"
            return rec

        # 2. Detect both objects using the camera.
        perception = ObjectPerception(env)
        estimated_positions = perception.estimate_object_positions()

        if (
            target_name not in estimated_positions
            or reference_name not in estimated_positions
        ):
            rec["failure_mode"] = "ObjectNotDetected"
            return rec

        target_est = np.asarray(
            estimated_positions[target_name], dtype=float
        )
        reference_est = np.asarray(
            estimated_positions[reference_name], dtype=float
        )

        rec["detection_success"] = True

        # 3. Record simulator ground truth for evaluation only.
        actual_states = env.get_object_states()
        target_actual = np.asarray(
            actual_states[target_name]["position"], dtype=float
        )

        rec["translation_error_cm"] = float(
            np.linalg.norm(target_est[:2] - target_actual[:2]) * 100
        )

        # 4. Select the verified grasp configuration for this object.
        cfg = planner.configure_for_object(target_name)

        grasp_position = target_est.copy()
        grasp_position[2] += cfg["offset"]

        rec["grasp_configuration"] = {
            "base": cfg["base"],
            "euler": cfg["euler"],
            "height_offset": cfg["offset"]
        }

        # 5. Check that the approach is reachable and collision-free.
        approach_position = grasp_position.copy()
        approach_position[2] += env.config["manipulation"]["approach_height"]

        orientation = p_orientation = planner.orientation()

        rec["estimated_target_position"] = target_est.tolist()
        rec["estimated_reference_position"] = reference_est.tolist()
        rec["grasp_position"] = grasp_position.tolist()
        rec["approach_position"] = approach_position.tolist()

        print("PIPELINE_REACHABILITY_INPUT:", {
            "object": target_name,
            "target_position": target_est.tolist(),
            "grasp_position": grasp_position.tolist(),
            "approach_position": approach_position.tolist()
        }, flush=True)

        if not planner.is_reachable(approach_position):
            rec["failure_mode"] = "UnreachableGrasp"
            return rec

        # 6. Calculate destination using estimated reference position.
        destination = planner.destination(
            reference_est,
            parsed["relation"],
            env.half_height(target_name),
            env.half_height(reference_name)
        )

        rec["estimated_target_position"] = target_est.tolist()
        rec["estimated_reference_position"] = reference_est.tolist()
        rec["grasp_position"] = grasp_position.tolist()
        rec["destination"] = destination

        # 7. Pick the object and record intermediate heights.
        before_pick = env.get_object_states()
        z_before = float(before_pick[target_name]["position"][2])

        planner.pick(grasp_position)

        after_pick = env.get_object_states()
        z_after = float(after_pick[target_name]["position"][2])

        rec["grasp_debug"] = {
            "height_before": z_before,
            "height_after_lift": z_after,
            "height_change": z_after - z_before,
            "lift_threshold": verifier.lift_threshold
        }

        rec["grasp_success"] = verifier.verify_pick(
            z_before,
            z_after
        )

        if not rec["grasp_success"]:
            rec["failure_mode"] = "FailedGrasp"
            return rec

        # 8. Place the object.
        planner.place(destination, relation=parsed['relation'])

        final_states = env.get_object_states()

        rec["place_success"] = verifier.verify_task(
            True,
            final_states[target_name]["position"],
            destination,
            final_states[target_name]["position"],
            final_states[reference_name]["position"],
            parsed["relation"]
        )

        rec["task_success"] = rec["place_success"]

        if not rec["task_success"]:
            rec["failure_mode"] = "IncorrectPlacement"

        rec["final_position"] = final_states[target_name]["position"]

    except Exception as e:
        rec["failure_mode"] = type(e).__name__
        rec["error"] = str(e)

    finally:
        rec["execution_time_s"] = time.time() - t0

    return rec

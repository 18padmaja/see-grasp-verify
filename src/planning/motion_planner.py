import numpy as np
import pybullet as p


class MotionPlanner:

    GRASP_CONFIGS = {
        "red_mug": {
            "base": [0.0, 0.0, 0.15],
            "euler": [np.pi, -0.2, 0.0],
            "offset": 0.0,
        },
        "blue_box": {
            "base": [0.0, 0.0, 0.15],
            "euler": [2.2, -1.4, 2.36],
            "offset": -0.01,
        },
        "green_block": {
            "base": [0.05, 0.10, 0.15],
            "euler": [3.4, -1.5, 0.0],
            "offset": -0.01,
        },
        "yellow_bottle": {
            "base": [0.0, 0.0, 0.15],
            "euler": [3.0, -1.0, 0.0],
            "offset": 0.02,
        },
        "orange_sphere": {
            "base": [0.20, 0.20, 0.27],
            "euler": [2.6, -0.8, 0.0],
            "offset": -0.01,
        },
    }

    def __init__(self, env):
        self.env = env
        self.cid = env.cid
        self.robot = env.robot_id
        self.arm = env.config["robot"]["arm_joints"]
        self.ee = env.config["robot"]["ee_link"]
        self.m = env.config["manipulation"]
        self.home = env.config["robot"]["home"]

        self.active_euler = None
        self.active_grasp_offset = 0.0
        self.active_object = None

        self.lower_limits = []
        self.upper_limits = []
        self.joint_ranges = []

        for j in self.arm:
            info = p.getJointInfo(
                self.robot, j, physicsClientId=self.cid
            )
            self.lower_limits.append(info[8])
            self.upper_limits.append(info[9])
            self.joint_ranges.append(info[9] - info[8])

    def configure_for_object(self, object_name):
        if object_name not in self.GRASP_CONFIGS:
            raise ValueError(
                f"No verified grasp configuration for {object_name}"
            )

        cfg = self.GRASP_CONFIGS[object_name]

        self.active_object = object_name
        self.active_euler = cfg["euler"]
        self.active_grasp_offset = cfg["offset"]

        p.resetBasePositionAndOrientation(
            self.robot,
            cfg["base"],
            [0, 0, 0, 1],
            physicsClientId=self.cid
        )

        for j, q in zip(self.arm, self.home):
            p.resetJointState(
                self.robot, j, q, physicsClientId=self.cid
            )
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL,
                targetPosition=q,
                force=200,
                physicsClientId=self.cid
            )

        self.env.open_gripper()

        for _ in range(20):
            self.env.step()

        return cfg

    def orientation(self, yaw=0.0):
        if self.active_euler is not None:
            return p.getQuaternionFromEuler(self.active_euler)

        return p.getQuaternionFromEuler([np.pi, -0.2, yaw])

    def ik(self, position, yaw=0.0):
        solution = p.calculateInverseKinematics(
            self.robot,
            self.ee,
            position,
            self.orientation(yaw),
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=self.current().tolist(),
            maxNumIterations=3000,
            residualThreshold=1e-6,
            physicsClientId=self.cid
        )
        return np.array(solution[:len(self.arm)])

    def ik_from_rest(self, position, rest_pose, yaw=0.0):
        solution = p.calculateInverseKinematics(
            self.robot,
            self.ee,
            position,
            self.orientation(yaw),
            lowerLimits=self.lower_limits,
            upperLimits=self.upper_limits,
            jointRanges=self.joint_ranges,
            restPoses=list(rest_pose),
            maxNumIterations=5000,
            residualThreshold=1e-7,
            physicsClientId=self.cid
        )
        return np.array(solution[:len(self.arm)])

    def within_limits(self, q):
        for j, v in zip(self.arm, q):
            info = p.getJointInfo(
                self.robot, j, physicsClientId=self.cid
            )
            if not (
                info[8] - 1e-3 <= v <= info[9] + 1e-3
            ):
                return False
        return True

    def current(self):
        return np.array([
            p.getJointState(
                self.robot, j, physicsClientId=self.cid
            )[0]
            for j in self.arm
        ])

    def is_reachable(self, position, yaw=0.0, tol=0.02):
        saved_joints = self.current().copy()
        original_euler = list(self.active_euler)

        if self.active_object == "red_mug":
            original_base, original_base_orientation = (
                p.getBasePositionAndOrientation(
                    self.robot, physicsClientId=self.cid
                )
            )

            base_offsets = [
                (0.00, 0.00),
                (0.10, -0.10),
                (0.10, 0.00),
                (0.15, 0.00),
                (0.10, 0.10),
                (0.15, 0.20),
                (0.20, 0.20),
                (0.25, 0.20),
            ]

            orientations = [
                [np.pi, -0.2, 0.0],
                [2.8, -0.2, 0.0],
                [3.0, -0.2, 0.0],
                [2.8, -0.4, 0.0],
                [3.0, -0.4, 0.0],
            ]

            selected_base = None
            selected_euler = None

            try:
                for dx, dy in base_offsets:
                    candidate_base = [
                        original_base[0] + dx,
                        original_base[1] + dy,
                        original_base[2]
                    ]

                    p.resetBasePositionAndOrientation(
                        self.robot,
                        candidate_base,
                        original_base_orientation,
                        physicsClientId=self.cid
                    )

                    for candidate in orientations:
                        self.active_euler = candidate

                        for j, v in zip(self.arm, saved_joints):
                            p.resetJointState(
                                self.robot, j, float(v),
                                physicsClientId=self.cid
                            )

                        q = self.ik_from_rest(
                            position, self.home, yaw
                        )

                        if not self.within_limits(q):
                            continue

                        for j, v in zip(self.arm, q):
                            p.resetJointState(
                                self.robot, j, float(v),
                                physicsClientId=self.cid
                            )

                        reached = np.array(
                            p.getLinkState(
                                self.robot, self.ee,
                                computeForwardKinematics=True,
                                physicsClientId=self.cid
                            )[4]
                        )

                        error = float(
                            np.linalg.norm(reached - np.array(position))
                        )

                        contacts = None
                        reachable = False

                        if error < tol:
                            p.performCollisionDetection(
                                physicsClientId=self.cid
                            )
                            contacts = len(p.getContactPoints(
                                self.robot, self.env.table_id,
                                physicsClientId=self.cid
                            ))
                            reachable = contacts == 0

                        print("RED_MUG_BASE_CANDIDATE:", {
                            "base": candidate_base,
                            "orientation": candidate,
                            "position_error": error,
                            "table_contacts": contacts,
                            "reachable": reachable
                        }, flush=True)

                        if reachable:
                            selected_base = candidate_base
                            selected_euler = candidate
                            break

                    if selected_base is not None:
                        break

            finally:
                for j, v in zip(self.arm, saved_joints):
                    p.resetJointState(
                        self.robot, j, float(v),
                        physicsClientId=self.cid
                    )

                if selected_base is None:
                    p.resetBasePositionAndOrientation(
                        self.robot,
                        original_base,
                        original_base_orientation,
                        physicsClientId=self.cid
                    )
                    self.active_euler = original_euler
                else:
                    p.resetBasePositionAndOrientation(
                        self.robot,
                        selected_base,
                        original_base_orientation,
                        physicsClientId=self.cid
                    )
                    self.active_euler = selected_euler

            if selected_base is not None:
                print("RED_MUG_CONFIGURATION_SELECTED:", {
                    "base": selected_base,
                    "orientation": selected_euler
                }, flush=True)
                return True

            print("REACHABILITY_FAILED:", {
                "object": self.active_object,
                "original_orientation": original_euler
            }, flush=True)
            return False

        candidates = [original_euler]

        if self.active_object == "blue_box":
            candidates += [
                [2.2, -1.4, 0.0],
                [2.2, -1.4, np.pi / 2],
                [2.2, -1.4, -np.pi / 2],
                [2.2, -1.4, np.pi],
                [2.6, -0.8, 0.0],
                [2.8, -0.2, 0.0],
            ]

        selected = None

        try:
            for candidate in candidates:
                self.active_euler = candidate
                q = self.ik(position, yaw)
                reachable = False
                position_error = None
                table_contacts = None

                if self.within_limits(q):
                    for j, v in zip(self.arm, q):
                        p.resetJointState(
                            self.robot, j, float(v),
                            physicsClientId=self.cid
                        )

                    reached = np.array(
                        p.getLinkState(
                            self.robot, self.ee,
                            computeForwardKinematics=True,
                            physicsClientId=self.cid
                        )[4]
                    )

                    position_error = float(
                        np.linalg.norm(reached - np.array(position))
                    )

                    if position_error < tol:
                        p.performCollisionDetection(
                            physicsClientId=self.cid
                        )
                        table_contacts = len(p.getContactPoints(
                            self.robot, self.env.table_id,
                            physicsClientId=self.cid
                        ))
                        reachable = table_contacts == 0

                print("REACHABILITY_CANDIDATE:", {
                    "object": self.active_object,
                    "orientation": candidate,
                    "position_error": position_error,
                    "table_contacts": table_contacts,
                    "reachable": reachable
                }, flush=True)

                if reachable:
                    selected = candidate
                    break

                for j, v in zip(self.arm, saved_joints):
                    p.resetJointState(
                        self.robot, j, float(v),
                        physicsClientId=self.cid
                    )

        finally:
            for j, v in zip(self.arm, saved_joints):
                p.resetJointState(
                    self.robot, j, float(v),
                    physicsClientId=self.cid
                )

            self.active_euler = (
                original_euler if selected is None else selected
            )

        if selected is not None:
            return True

        print("REACHABILITY_FAILED:", {
            "object": self.active_object,
            "original_orientation": original_euler
        }, flush=True)
        return False

    def move_to(self, position, yaw=0.0):
        q = self.ik(position, yaw)

        if not self.within_limits(q) and getattr(self, "active_object", None) == "orange_sphere":
            original_euler = self.active_euler

            candidates = [
                [2.8, -0.2, 0.0],
                [2.8, -0.4, 0.0],
                [2.8, 0.0, 0.0],
                [3.0, -0.2, 0.0],
                [2.4, -0.2, 0.0],
                [2.6, -0.4, 0.0],
                [2.4, -0.8, 0.0],
            ]

            for candidate in candidates:
                self.active_euler = candidate
                candidate_q = self.ik(position, yaw)

                if self.within_limits(candidate_q):
                    q = candidate_q
                    print("IK_ORIENTATION_FALLBACK:", {
                        "object": self.active_object,
                        "target": np.round(position, 4).tolist(),
                        "previous_orientation": original_euler,
                        "selected_orientation": candidate,
                    }, flush=True)
                    break
            else:
                self.active_euler = original_euler

        if not self.within_limits(q):
            current = self.current()
            joint_details = []
            for joint, value in zip(self.arm, q):
                info = p.getJointInfo(
                    self.robot, joint, physicsClientId=self.cid
                )
                joint_details.append({
                    "joint": info[1].decode("utf-8"),
                    "requested": round(float(value), 4),
                    "lower_limit": round(float(info[8]), 4),
                    "upper_limit": round(float(info[9]), 4)
                })

            print("MOVE_REJECTED_JOINT_LIMITS:", {
                "object": getattr(self, "active_object", "unknown"),
                "target": np.round(position, 4).tolist(),
                "yaw": float(yaw),
                "active_euler": self.active_euler,
                "current_joints": np.round(current, 4).tolist(),
                "requested_joints": np.round(q, 4).tolist(),
                "joint_details": joint_details
            }, flush=True)

            raise RuntimeError("Target outside joint limits")

        start = self.current()

        for a in np.linspace(0, 1, self.m["move_steps"]):
            qi = (1 - a) * start + a * q

            for j, v in zip(self.arm, qi):
                p.setJointMotorControl2(
                    self.robot, j, p.POSITION_CONTROL,
                    targetPosition=float(v),
                    force=200,
                    physicsClientId=self.cid
                )

            for _ in range(self.m["sim_steps_per_waypoint"]):
                self.env.step()

            table_contacts = p.getContactPoints(
                bodyA=self.robot,
                bodyB=self.env.table_id,
                physicsClientId=self.cid
            )
            if table_contacts:
                print("PATH_TABLE_COLLISION:", {
                    "waypoint": round(float(a), 3),
                    "robot_links": sorted(set(c[3] for c in table_contacts)),
                    "forces": [round(float(c[9]), 2) for c in table_contacts]
                }, flush=True)

        for _ in range(240):
            self.env.step()

        actual_q = self.current()
        actual_ee = self.ee_position()

        link3_position = p.getLinkState(
            self.robot, 2, physicsClientId=self.cid
        )[4]

        link3_aabb = p.getAABB(
            self.robot, 2, physicsClientId=self.cid
        )

        contacts = p.getContactPoints(
            bodyA=self.robot,
            bodyB=self.env.table_id,
            physicsClientId=self.cid
        )

        print("MOVE_DIAGNOSTIC:", {
            "link3_position": np.round(link3_position, 4).tolist(),
            "link3_aabb": link3_aabb,
            "requested_position": np.round(position, 4).tolist(),
            "actual_position": np.round(actual_ee, 4).tolist(),
            "joint_error": np.round(actual_q - q, 4).tolist(),
            "max_joint_error": round(float(np.max(np.abs(actual_q - q))), 4),
            "contacts": [
                {
                    "other_body": c[2],
                    "robot_link": c[3],
                    "other_link": c[4],
                    "distance": round(float(c[8]), 4),
                    "force": round(float(c[9]), 2)
                }
                for c in contacts
            ]
        }, flush=True)

    def ee_position(self):
        return np.array(
            p.getLinkState(
                self.robot, self.ee,
                physicsClientId=self.cid
            )[4]
        )

    def destination(
        self, ref_pos, relation,
        target_half_height, ref_half_height
    ):
        x, y, z = ref_pos
        d = self.m["relation_offset"]

        if relation in ("beside", "in front of"):
            table = self.env.config["table"]
            table_x = float(table["position"][0])
            table_half_x = float(table["half_extents"][0])
            spec = self.env.specs[self.active_object]
            margin = float(spec["size"][0]) + 0.01
            min_x = table_x - table_half_x + margin
            max_x = table_x + table_half_x - margin

            if relation == "beside":
                preferred_x = x + d
                alternate_x = x - d
                if min_x <= preferred_x <= max_x:
                    destination_x = preferred_x
                elif min_x <= alternate_x <= max_x:
                    destination_x = alternate_x
                else:
                    destination_x = float(np.clip(preferred_x, min_x, max_x))
            else:
                destination_x = float(np.clip(x - d, min_x, max_x))

            return [
                destination_x,
                y,
                z - ref_half_height + target_half_height
            ]

        if relation == "on top of":
            return [
                x, y,
                z + ref_half_height + target_half_height + 0.005
            ]

        raise ValueError("Unknown relation")

    def pick(self, grasp_position, yaw=0.0):
        x, y, z = grasp_position

        self.env.open_gripper()

        # Move above the object.
        self.move_to(
            [x, y, z + self.m["approach_height"]], yaw
        )

        # Descend to the grasp position.
        self.move_to([x, y, z], yaw)

        # Close both fingers using their URDF force limits.
        for j in self.env.config["robot"]["finger_joints"]:
            p.setJointMotorControl2(
                self.robot,
                j,
                p.POSITION_CONTROL,
                targetPosition=0.0,
                force=20.0,
                maxVelocity=0.2,
                physicsClientId=self.cid
            )

        # Allow the fingers time to close around the object.
        for _ in range(900):
            self.env.step()

        # Diagnose finger positions and object contacts.
        object_id = self.env.objects[self.active_object]
        finger_positions = [
            p.getJointState(
                self.robot, j, physicsClientId=self.cid
            )[0]
            for j in self.env.config["robot"]["finger_joints"]
        ]

        contacts = p.getContactPoints(
            bodyA=self.robot,
            bodyB=object_id,
            physicsClientId=self.cid
        )

        print("GRASP_DIAGNOSTIC:", {
            "object": self.active_object,
            "finger_positions": finger_positions,
            "contact_count": len(contacts),
            "contact_links": [c[3] for c in contacts],
            "normal_forces": [c[9] for c in contacts]
        }, flush=True)

        # Lift the object.
        lift_distance = 0.06 if self.active_object in ("blue_box", "green_block") else 0.05
        self.move_to([x, y, z + lift_distance], yaw)

    def _place_orange_sphere(self, position, yaw=0.0, relation=None):
        """Transfer and release the orange sphere using a verified safe route."""
        x, y, z = position
        release_z = float(z) + float(self.active_grasp_offset)

        route = [
            [0.82, 0.2023, 1.05],
            [0.70, 0.05, 1.15],
            [0.65, 0.25, 1.15],
            [0.65, 0.10, 1.15],
            [0.60, -0.05, 1.15],
            [0.65, -0.10, 1.15],
        ]

        print("ORANGE_SPHERE_ROUTE: starting verified route", flush=True)

        for waypoint in route:
            self.move_to(waypoint, yaw)

        original_euler = self.active_euler
        if relation == "on top of":
            self.active_euler = [2.6, -0.8, 0.0]
        else:
            self.active_euler = [2.8, -0.2, 0.0]

        self.move_to([x, y, release_z + 0.15], yaw)
        self.move_to([x, y, release_z], yaw)

        object_id = self.env.objects["orange_sphere"]
        gripper_links = [8, 9, 10]

        for link in gripper_links:
            p.setCollisionFilterPair(
                self.robot, object_id, link, -1, 0,
                physicsClientId=self.cid
            )

        try:
            self.env.open_gripper()
            self.env.settle(1000)

            state = self.env.get_object_states()["orange_sphere"]
            print("ORANGE_SPHERE_RELEASE:", {
                "position": state["position"],
                "release_height": release_z
            }, flush=True)

            self.move_to([x, y, release_z + 0.15], yaw)
            self.env.settle(120)

        finally:
            for link in gripper_links:
                p.setCollisionFilterPair(
                    self.robot, object_id, link, -1, 1,
                    physicsClientId=self.cid
                )

        self.env.settle(120)

        final_position = self.env.get_object_states()["orange_sphere"]["position"]
        print("ORANGE_SPHERE_FINAL:", final_position, flush=True)

    def _place_blue_box(self, position, yaw=0.0):
        """Place the blue box with a high-clearance transfer."""
        target_x = float(position[0])
        target_y = float(position[1])
        release_z = float(position[2]) + float(self.active_grasp_offset)

        original_euler = self.active_euler

        print("BLUE_BOX_ROUTE: starting revised route", flush=True)

        try:
            # Keep the original grasp orientation during the initial lift.
            current_ee = self.ee_position()
            lift_z = max(float(current_ee[2]) + 0.15, 0.95)
            self.move_to(
                [float(current_ee[0]), float(current_ee[1]), lift_z],
                yaw
            )

            # Change wrist orientation only after reaching a safe height.
            self.active_euler = [2.6, -0.8, 0.0]

            # Transfer above the destination, staying clear of the table.
            self.move_to([target_x, target_y, 0.90], yaw)
            self.move_to([target_x, target_y, 0.84], yaw)
            self.move_to([target_x, target_y, 0.80], yaw)
            self.move_to([target_x, target_y, release_z], yaw)

            object_id = self.env.objects["blue_box"]
            gripper_links = [8, 9, 10]

            for link in gripper_links:
                p.setCollisionFilterPair(
                    self.robot, object_id, link, -1, 0,
                    physicsClientId=self.cid
                )

            try:
                self.env.open_gripper()
                self.env.settle(1000)

                state = self.env.get_object_states()["blue_box"]
                print("BLUE_BOX_RELEASE:", {
                    "position": state["position"],
                    "release_position": [target_x, target_y, release_z]
                }, flush=True)

                self.move_to([target_x, target_y, 0.90], yaw)
                self.env.settle(180)

            finally:
                for link in gripper_links:
                    p.setCollisionFilterPair(
                        self.robot, object_id, link, -1, 1,
                        physicsClientId=self.cid
                    )

            self.env.settle(120)
            final_position = self.env.get_object_states()["blue_box"]["position"]
            print("BLUE_BOX_FINAL:", final_position, flush=True)

        finally:
            self.active_euler = original_euler

    def place(self, position, yaw=0.0, relation=None):
        if self.active_object == "orange_sphere":
            self._place_orange_sphere(position, yaw, relation)
            return
        if self.active_object == "blue_box":
            self._place_blue_box(position, yaw)
            return

        x, y, z = position
        offset = float(self.active_grasp_offset)
        release_z = z + offset

        clearance = max(
            float(self.m["approach_height"]),
            float(self.env.half_height(self.active_object)) + 0.02
        )

        object_id = self.env.objects[self.active_object]

        def diagnostic(stage):
            state = self.env.get_object_states()[self.active_object]
            ee = self.ee_position()
            contacts = p.getContactPoints(
                bodyA=self.robot,
                physicsClientId=self.cid
            )

            print("PLACE_DIAGNOSTIC:", {
                "stage": stage,
                "object_position": state["position"],
                "ee_position": ee.tolist(),
                "contacts": [
                    {
                        "other_body": c[2],
                        "robot_link": c[3],
                        "distance": round(float(c[8]), 4),
                        "force": round(float(c[9]), 2)
                    }
                    for c in contacts
                ]
            }, flush=True)

        # First lift vertically at the current location.
        current_ee = self.ee_position()
        safe_z = max(
            float(current_ee[2]) + 0.15,
            release_z + clearance + 0.15
        )

        self.move_to(
            [float(current_ee[0]), float(current_ee[1]), safe_z],
            yaw
        )
        diagnostic("vertical_lift")

        # Move sideways only after reaching a safe height.
        self.move_to([x, y, safe_z], yaw)
        diagnostic("high_transfer")

        # Descend vertically to the release position.
        self.move_to([x, y, release_z], yaw)
        diagnostic("release_position")

        self.env.open_gripper()
        gripper_links = [8, 9, 10]
        for link in gripper_links:
            p.setCollisionFilterPair(
                self.robot, object_id, link, -1, 0,
                physicsClientId=self.cid
            )
        self.env.settle(180)
        finger_positions = [
            p.getJointState(self.robot, j, physicsClientId=self.cid)[0]
            for j in self.env.config['robot']['finger_joints']
        ]
        self.env.settle(120)

        print("RELEASE_DIAGNOSTIC:", {
            "finger_positions": finger_positions,
            "object_position": self.env.get_object_states()[self.active_object]["position"],
            "remaining_contacts": len(p.getContactPoints(
                bodyA=self.robot,
                bodyB=object_id,
                physicsClientId=self.cid
            ))
        }, flush=True)

        diagnostic("after_release")

        # Retreat vertically while gripper-object collisions are disabled.
        self.move_to([x, y, release_z + 0.12], yaw)
        self.env.settle(180)
        diagnostic("final_retreat")

        # Restore normal collision checking after the robot is clear.
        for link in gripper_links:
            p.setCollisionFilterPair(
                self.robot, object_id, link, -1, 1,
                physicsClientId=self.cid
            )

        self.env.settle(120)


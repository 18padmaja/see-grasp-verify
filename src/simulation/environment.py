import time
import numpy as np
import pybullet as p
import pybullet_data
from src.utils import load_config


class SimulationEnvironment:
    def __init__(self, config_path="configs/default.yaml", gui=None):
        self.config = load_config(config_path)
        self.gui = self.config["simulation"]["gui"] if gui is None else gui
        self.cid = p.connect(p.GUI if self.gui else p.DIRECT)
        if self.cid < 0:
            raise RuntimeError("PyBullet connection failed")
        self.robot_id = None
        self.table_id = None
        self.objects = {}
        self.specs = {}
        self.reset_scene()

    @property
    def physics_client(self):
        return self.cid

    def intrinsics(self):
        c = self.config["camera"]
        f = c["height"] / (2 * np.tan(np.radians(c["fov"]) / 2))
        return {"fx": f, "fy": f, "cx": c["width"] / 2, "cy": c["height"] / 2}

    def reset_scene(self):
        k = dict(physicsClientId=self.cid)
        p.resetSimulation(**k)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), **k)
        p.setGravity(0, 0, self.config["simulation"]["gravity"], **k)
        p.setTimeStep(self.config["simulation"]["time_step"], **k)
        p.loadURDF("plane.urdf", **k)
        t = self.config["table"]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=t["half_extents"], **k)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=t["half_extents"], rgbaColor=[0.5, 0.35, 0.2, 1], **k)
        self.table_id = p.createMultiBody(0, col, vis, t["position"], **k)
        r = self.config["robot"]
        self.robot_id = p.loadURDF(r["model"], r["position"], useFixedBase=True, **k)
        for j, q in zip(r["arm_joints"], r["home"]):
            p.resetJointState(self.robot_id, j, q, **k)
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL, targetPosition=q, force=200, **k)
        self.open_gripper()
        self.objects, self.specs = {}, {}
        for s in self.config["objects"]:
            self.objects[s["name"]] = self._spawn(s)
            self.specs[s["name"]] = s
        self.settle(self.config["simulation"]["settle_steps"])

    def _spawn(self, s, position=None):
        k = dict(physicsClientId=self.cid)
        sz = s["size"]
        if s["shape"] == "box":
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=sz, **k)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=sz, rgbaColor=s["color"], **k)
        elif s["shape"] == "cylinder":
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=sz[0], height=2 * sz[1], **k)
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=sz[0], length=2 * sz[1], rgbaColor=s["color"], **k)
        elif s["shape"] == "sphere":
            col = p.createCollisionShape(p.GEOM_SPHERE, radius=sz[0], **k)
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=sz[0], rgbaColor=s["color"], **k)
        else:
            raise ValueError("Unsupported shape " + str(s["shape"]))
        body = p.createMultiBody(0.15, col, vis, position or s["position"], **k)
        p.changeDynamics(body, -1, lateralFriction=1.0, spinningFriction=0.01, **k)
        return body

    def place_object(self, name, position, quat=(0, 0, 0, 1)):
        p.resetBasePositionAndOrientation(self.objects[name], position, quat, physicsClientId=self.cid)

    def half_height(self, name):
        s = self.specs[name]
        return s["size"][1] if s["shape"] == "cylinder" else s["size"][2] if s["shape"] == "box" else s["size"][0]

    def step(self):
        p.stepSimulation(physicsClientId=self.cid)

    def settle(self, n=300):
        for _ in range(n):
            self.step()

    def get_object_states(self):
        out = {}
        for n, b in self.objects.items():
            pos, orn = p.getBasePositionAndOrientation(b, physicsClientId=self.cid)
            out[n] = {"position": list(pos), "orientation": list(orn)}
        return out

    def get_camera_data(self):
        c = self.config["camera"]
        w, h = c["width"], c["height"]
        view = p.computeViewMatrix(c["position"], c["target"], c["up"], physicsClientId=self.cid)
        proj = p.computeProjectionMatrixFOV(c["fov"], w / h, c["near"], c["far"], physicsClientId=self.cid)
        img = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER,
                               flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=self.cid)
        rgb = np.array(img[2], dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        buf = np.array(img[3], dtype=np.float32).reshape(h, w)
        n, f = c["near"], c["far"]
        depth = (f * n / (f - (f - n) * buf)).astype(np.float32)
        seg = np.array(img[4], dtype=np.int64).reshape(h, w)
        return rgb, depth, seg

    def camera_to_world(self):
        c = self.config["camera"]

        view = np.array(
            p.computeViewMatrix(
                c["position"],
                c["target"],
                c["up"],
                physicsClientId=self.cid
            )
        ).reshape(4, 4).T

        return np.linalg.inv(view)

    def set_gripper(self, width):
        m = self.config["manipulation"]
        for j in self.config["robot"]["finger_joints"]:
            p.setJointMotorControl2(self.robot_id, j, p.POSITION_CONTROL, targetPosition=width,
                                    force=m["gripper_force"], physicsClientId=self.cid)

    def open_gripper(self):
        self.set_gripper(self.config["manipulation"]["gripper_open"])

    def close_gripper(self):
        self.set_gripper(self.config["manipulation"]["gripper_closed"])

    def run(self):
        print("Simulation running. Press Ctrl+C to stop.", flush=True)

        while True:
            self.step()
            if self.gui:
                time.sleep(1 / 60)

    def close(self):
        if p.isConnected(self.cid):
            p.disconnect(self.cid)

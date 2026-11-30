import pybullet as p
import pybullet_data

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
r = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
for i in range(p.getNumJoints(r)):
    i_ = p.getJointInfo(r, i)
    print(i, i_[1].decode(), i_[12].decode(), i_[2])

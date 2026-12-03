import mujoco, mujoco.viewer
m = mujoco.MjModel.from_xml_path("scene_tars.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
mujoco.viewer.launch(m, d)

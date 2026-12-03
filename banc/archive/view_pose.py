import sys, mujoco, mujoco.viewer, numpy as np, ik
side, cible, dz = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, cible)].copy()
js = ik.arm_joints(m, f"{side}_wrist_yaw_link")
e, k, s = ik.solve_ik(m, d, f"{side}_tcp", g + np.array([0, 0, dz]), js)
print("err_mm", round(e * 1000, 1), "butees", s)
for b1, b2 in ik.arm_contacts(m, d, side):
    print("  contact", b1, "/", b2)
mujoco.viewer.launch(m, d)

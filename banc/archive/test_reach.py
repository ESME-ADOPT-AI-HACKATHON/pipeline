import mujoco, numpy as np, ik
m = mujoco.MjModel.from_xml_path("scene_tars.xml")
d = mujoco.MjData(m)
C = ["comp_1", "comp_2", "comp_3", "comp_4", "ceint_1", "ceint_2", "ceint_3"]
print(f"{'bras':6}{'cible':9}{'err_mm':>8}{'it':>5}{'but':>5}  verdict")
for s in ("left", "right"):
    js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
    for c in C:
        mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
        g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
        e, k, sat = ik.solve_ik(m, d, f"{s}_tcp", g + np.array([0, 0, 0.03]), js)
        col = ik.arm_contacts(m, d, s)
        print(f"{s:6}{c:9}{e*1000:8.1f}{k:5d}{sat:5d}  "
              f"{'OK' if e < 0.01 and not col else 'NON'} {col[:2] if col else ''}")
    print(f"  ddl bras {len(js)}")

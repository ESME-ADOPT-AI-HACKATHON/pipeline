import mujoco, numpy as np, ik
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
base = {s: set(ik.arm_contacts(m, d, s)) for s in ("left", "right")}
for s, cs in (("left", ("comp_1", "comp_3")), ("right", ("comp_2", "comp_4"))):
    js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
    for c in cs:
        for nom, dz in (("approche", 0.10), ("saisie", 0.03)):
            mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
            g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
            e, _ = ik.solve_ik3(m, d, f"{s}_tcp", g + np.array([0, 0, dz]), js)
            pr = sorted(set(ik.arm_contacts(m, d, s)) - base[s])
            print(f"{s:5} {c} {nom:9} err={e*1000:5.1f} mm  {len(pr)} paires")
            for a, b in pr: print("      ", a, "/", b)

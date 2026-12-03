import mujoco, numpy as np, ik
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
jn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
an = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
print("articulations de main gauche")
for j in range(m.njnt):
    if "left_hand" in jn(j):
        a = [i for i in range(m.nu) if m.actuator_trnid[i, 0] == j]
        print(f"  {jn(j):34} range {m.jnt_range[j]}  actionneur "
              f"{an(a[0]) if a else 'AUCUN'}")
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
js = ik.arm_joints(m, "left_wrist_yaw_link")
g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "comp_1")].copy()
ik.solve_ik3(m, d, "left_tcp", g + np.array([0, 0, 0.10]), js)
bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
print("\nprofondeur des contacts en approche comp_1")
for c in d.contact[:d.ncon]:
    b1, b2 = bn(m.geom_bodyid[c.geom1]), bn(m.geom_bodyid[c.geom2])
    if "left" in b1 or "left" in b2:
        print(f"  {b1} / {b2}  dist={c.dist*1000:+.2f} mm")

import mujoco, numpy as np

m = mujoco.MjModel.from_xml_path("scene_tars.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)

gn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
bp = lambda n: d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]
sp = lambda n: d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)]

print("contacts totaux:", d.ncon)
for c in d.contact[:d.ncon]:
    a, b = gn(c.geom1), gn(c.geom2)
    if "plat_" in a or "plat_" in b:
        print(f"  PLATEAU {a} / {b}  dist={c.dist:+.4f}")

print("\npoignets (monde)")
for w in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
    print(" ", w, np.round(bp(w), 3))

print("\ncompartiments (monde)")
for s in ("comp_1", "comp_2", "comp_3", "comp_4"):
    print(" ", s, np.round(sp(s), 3))

print("\ndistances poignet -> compartiment")
for w in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
    for s in ("comp_1", "comp_2", "comp_3", "comp_4"):
        print(f"  {w[:5]} -> {s}: {np.linalg.norm(bp(w) - sp(s)):.3f} m")

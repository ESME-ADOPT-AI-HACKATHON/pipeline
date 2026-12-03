import mujoco, numpy as np, ik
from collections import Counter

m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
PLAT = ["comp_1", "comp_2", "comp_3", "comp_4"]
CEINT = ["ceint_1", "ceint_2", "ceint_3"]

def resume(col, side):
    c = Counter()
    for b1, b2 in col:
        arm, oth = (b1, b2) if side in b1 else (b2, b1)
        quoi = "contenant" if oth in ("plateau", "ceinture") else "corps"
        c[f"{quoi}/{'doigts' if 'hand' in arm else 'bras'}"] += 1
    return ", ".join(f"{k} x{v}" for k, v in c.items()) or "-"

print(f"{'bras':6}{'cible':9}{'phase':10}{'err_mm':>8}  contacts")
for s in ("left", "right"):
    js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
    for c in PLAT + CEINT:
        hi = 0.10 if c.startswith("comp") else 0.14
        for nom, dz in (("approche", hi), ("saisie", 0.03)):
            mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
            g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
            e, k, sat = ik.solve_ik(m, d, f"{s}_tcp", g + np.array([0, 0, dz]), js)
            print(f"{s:6}{c:9}{nom:10}{e*1000:8.1f}  {resume(ik.arm_contacts(m, d, s), s)}")

import mujoco, numpy as np, ik
from collections import Counter

m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
BASE = {s: Counter(ik.arm_contacts(m, d, s)) for s in ("left", "right")}
for s in BASE:
    print(f"base {s}: {sum(BASE[s].values())} contacts", dict(BASE[s]) or "")

def diff(col, s):
    out = Counter()
    for (b1, b2), n in (Counter(col) - BASE[s]).items():
        arm, oth = (b1, b2) if s in b1 else (b2, b1)
        quoi = "contenant" if oth in ("plateau", "ceinture") else "corps"
        out[f"{quoi}/{'doigts' if 'hand' in arm else 'bras'}"] += n
    return ", ".join(f"{k} x{v}" for k, v in out.items()) or "-"

CIB = {"left":  ["comp_1", "comp_3", "ceint_1", "ceint_2", "ceint_3"],
       "right": ["comp_2", "comp_4", "ceint_1", "ceint_2", "ceint_3"]}
print(f"\n{'bras':6}{'cible':9}{'phase':10}{'err_mm':>8}  nouveaux contacts")
for s in ("left", "right"):
    js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
    for c in CIB[s]:
        for nom, dz in (("approche", 0.10 if c[0] == "c" and c[1] == "o" else 0.14), ("saisie", 0.03)):
            mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
            g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
            e, k, sat = ik.solve_ik(m, d, f"{s}_tcp", g + np.array([0, 0, dz]), js)
            print(f"{s:6}{c:9}{nom:10}{e*1000:8.1f}  {diff(ik.arm_contacts(m, d, s), s)}")

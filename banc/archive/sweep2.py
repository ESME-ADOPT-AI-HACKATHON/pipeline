import mujoco, numpy as np, ik, itertools
from gen_plateau import ecrire
from collections import Counter

CONT = ("plateau", "ceinture")

def evalue():
    m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    base = {s: set(ik.arm_contacts(m, d, s)) for s in ("left", "right")}
    nc, nk, emax = 0, 0, 0.0
    for s, cs in (("left", ("comp_1", "comp_3")), ("right", ("comp_2", "comp_4"))):
        js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
        for c in cs:
            for dz in (0.10, 0.03):
                mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
                g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
                e, _ = ik.solve_ik3(m, d, f"{s}_tcp", g + np.array([0, 0, dz]), js)
                emax = max(emax, e)
                for p in set(ik.arm_contacts(m, d, s)) - base[s]:
                    if p[0] in CONT or p[1] in CONT: nk += 1
                    else: nc += 1
    return nc, nk, emax

res = []
for dx, dz, hy in itertools.product((0.18, 0.22, 0.26), (-0.16, -0.13, -0.10, -0.07), (0.14, 0.17, 0.20)):
    ecrire(dx, dz, hy)
    try: c, k, e = evalue()
    except Exception: c, k, e = 99, 99, 9.9
    res.append((c, k, e, dx, dz, hy))
    print(f"dx={dx} dz={dz:+.2f} hy={hy}  corps={c:3d} contenant={k:3d} err={e*1000:6.1f} mm")

print("\nclassement, corps d'abord")
for c, k, e, dx, dz, hy in sorted(res)[:8]:
    print(f"  corps={c:3d} contenant={k:3d} err={e*1000:6.1f} mm  ->  dx={dx} dz={dz:+.2f} hy={hy}")

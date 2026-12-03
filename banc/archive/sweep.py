import mujoco, numpy as np, ik, pathlib, itertools
from collections import Counter

def ecrire(dx, dz, hy, hx=0.12, rim=0.015, w=0.005):
    C, S = 'rgba="0.75 0.76 0.78 1" density="600"', []
    g = [f'<geom name="plat_fond" type="box" size="{hx} {hy} 0.005" pos="0 0 -0.005" {C}/>',
         f'<geom name="plat_av" type="box" size="{w} {hy} {rim}" pos="{hx+w} 0 {rim}" {C}/>',
         f'<geom name="plat_ar" type="box" size="{w} {hy} {rim}" pos="{-hx-w} 0 {rim}" {C}/>',
         f'<geom name="plat_g" type="box" size="{hx} {w} {rim}" pos="0 {hy+w} {rim}" {C}/>',
         f'<geom name="plat_d" type="box" size="{hx} {w} {rim}" pos="0 {-hy-w} {rim}" {C}/>',
         f'<geom name="plat_sx" type="box" size="0.004 {hy} {rim*.8:.4f}" pos="0 0 {rim*.8:.4f}" {C}/>',
         f'<geom name="plat_sy" type="box" size="{hx} 0.004 {rim*.8:.4f}" pos="0 0 {rim*.8:.4f}" {C}/>']
    for i, (sx, sy) in enumerate([(hx/2, hy/2), (hx/2, -hy/2), (-hx/2, hy/2), (-hx/2, -hy/2)]):
        S.append(f'<site name="comp_{i+1}" pos="{sx:.4f} {sy:.4f} 0.010" size="0.012" group="0"/>')
    pathlib.Path("plateau.xml").write_text(
        f'<mujoco model="plateau">\n  <body name="plateau" pos="{dx} 0 {dz}">\n    '
        + "\n    ".join(g + S) + "\n  </body>\n</mujoco>\n")

def evalue():
    m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    base = {s: Counter(ik.arm_contacts(m, d, s)) for s in ("left", "right")}
    tot, emax = 0, 0.0
    for s, cs in (("left", ("comp_1", "comp_3")), ("right", ("comp_2", "comp_4"))):
        js = ik.arm_joints(m, f"{s}_wrist_yaw_link")
        for c in cs:
            for dz in (0.10, 0.03):
                mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
                g = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, c)].copy()
                e, _, _ = ik.solve_ik(m, d, f"{s}_tcp", g + np.array([0, 0, dz]), js)
                emax = max(emax, e)
                tot += sum((Counter(ik.arm_contacts(m, d, s)) - base[s]).values())
    return tot, emax

res = []
for dx, dz, hy in itertools.product((0.22, 0.26, 0.30), (-0.10, -0.07, -0.04, 0.0, 0.03), (0.11, 0.14, 0.17)):
    ecrire(dx, dz, hy)
    try:
        t, e = evalue()
    except Exception as ex:
        t, e = 999, 9.9
    res.append((t, e, dx, dz, hy))
    print(f"dx={dx} dz={dz:+.2f} hy={hy}  contacts={t:3d}  err_max={e*1000:6.1f} mm")

print("\nmeilleures configurations")
for t, e, dx, dz, hy in sorted(res)[:6]:
    print(f"  contacts={t:3d} err_max={e*1000:6.1f} mm  ->  dx={dx} dz={dz:+.2f} demi_largeur={hy}")

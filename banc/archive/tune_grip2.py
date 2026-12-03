import mujoco, numpy as np, ik, sys
from gtools import m, d, jn, ACT, OBJ, bp

SIDE = sys.argv[1] if len(sys.argv) > 1 else "right"
CIB = sys.argv[2] if len(sys.argv) > 2 else "flacon"
js = ik.arm_joints(m, f"{SIDE}_wrist_yaw_link")
sgn = 1.0 if SIDE == "left" else -1.0
AXE = np.array([1.0, 0.0, 0.0])
FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
EST_MAIN = lambda b: (f"{SIDE}_hand" in b) or (f"{SIDE}_wrist" in b)

GM = [g for g in range(m.ngeom) if EST_MAIN(bn(m.geom_bodyid[g])) and m.geom_contype[g]]
FR0, CD0 = m.geom_friction.copy(), m.geom_condim.copy()

def contact_main(mode):
    m.geom_friction[:] = FR0
    m.geom_condim[:] = CD0
    if mode == "renforce":
        for g in GM:
            m.geom_friction[g] = (2.0, 0.05, 0.002)
            m.geom_condim[g] = 6

def doigts(frac):
    o = {}
    for j in range(m.njnt):
        n = jn(j)
        if f"{SIDE}_hand" in n and any(k in n for k in FLEX):
            lo, hi = m.jnt_range[j]
            o[ACT[j]] = frac * (lo if abs(lo) > abs(hi) else hi)
    return o

def ouverte(add=0.9):
    o = {}
    for j in js:
        q = float(m.key_qpos[0][m.jnt_qposadr[j]])
        if "shoulder_roll" in jn(j):
            lo, hi = m.jnt_range[j]
            q = float(np.clip(q + sgn * add, lo, hi))
        o[ACT[j]] = q
    return o

def pose(p, axe=None):
    dd = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, dd, 0); mujoco.mj_forward(m, dd)
    if axe is None:
        ep, _ = ik.solve_ik3(m, dd, f"{SIDE}_tcp", p, js); er = 0.0
    else:
        ep, er, _ = ik.solve_ik5(m, dd, f"{SIDE}_tcp", p, js, AXE, axe)
    return {ACT[j]: float(dd.qpos[m.jnt_qposadr[j]]) for j in js}, ep, er

mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
PO = bp(CIB).copy()
EP = bp(f"{SIDE}_shoulder_yaw_link").copy()
CACHE = {}

def poses(dzg):
    if dzg not in CACHE:
        pg = PO + np.array([0.0, 0.0, dzg])
        u = pg - EP; u[2] = 0.0; u /= np.linalg.norm(u)
        sor, _, _ = pose(PO + np.array([0, sgn * 0.28, 0.25]))
        pre, _, _ = pose(pg + np.array([0, 0, 0.18]), u)
        sai, e, r = pose(pg, u)
        lev, _, _ = pose(pg + np.array([0, 0, 0.15]), u)
        CACHE[dzg] = (sor, pre, sai, lev, e, r)
    return CACHE[dzg]

def forces():
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{CIB}_g")
    ft, n, f = np.zeros(6), 0, 0.0
    for k in range(d.ncon):
        c = d.contact[k]
        if gid in (c.geom1, c.geom2):
            b1, b2 = bn(m.geom_bodyid[c.geom1]), bn(m.geom_bodyid[c.geom2])
            if EST_MAIN(b1) or EST_MAIN(b2):
                mujoco.mj_contactForce(m, d, k, ft)
                n += 1; f += abs(float(ft[0]))
    return n, f

def rampe(c, n, tenue=150):
    s, t = d.ctrl.copy(), d.ctrl.copy()
    for a, x in c.items(): t[a] = x
    for i in range(n + tenue):
        d.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
        mujoco.mj_step(m, d)

def incl(o):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o)
    z = d.xmat[b].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0))))

def essai(dzg, frac, mode):
    contact_main(mode)
    mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = m.key_ctrl[0]; mujoco.mj_forward(m, d)
    sor, pre, sai, lev, e, r = poses(dzg)
    z0 = bp(CIB)[2]
    rampe({**ouverte(), **doigts(0.0)}, 300)
    rampe(sor, 300); rampe(pre, 300); rampe(sai, 250)
    rampe(doigts(frac), 300, 300)
    n1, f1 = forces()
    rampe(lev, 300, 400)
    n2, _ = forces()
    return e, r, n1, f1, n2, bp(CIB)[2] - z0, incl(CIB)

print(f"objet {CIB} cote {SIDE}, hauteur initiale {PO[2]:.3f}\n")
print(f"{'contact':>9}{'dzg':>6}{'frac':>6}{'pts_f':>6}{'N_f':>7}{'pts_l':>6}"
      f"{'levee_mm':>10}{'incl_deg':>9}{'ok':>5}")
res = []
for mode in ("standard", "renforce"):
    for dzg in (0.02, 0.03, 0.04):
        for frac in (0.45, 0.50, 0.55, 0.60, 0.70):
            e, r, n1, f1, n2, dz, ti = essai(dzg, frac, mode)
            ok = (dz > 0.05) and (ti < 20.0) and (n2 > 0)
            res.append((dz if ok else -1.0, dz, ti, dzg, frac, mode))
            print(f"{mode:>9}{dzg:6.2f}{frac:6.2f}{n1:6d}{f1:7.1f}{n2:6d}"
                  f"{dz*1000:10.1f}{ti:9.1f}{'OUI' if ok else '-':>5}")
print("\nreussites")
for t in sorted(res, reverse=True)[:6]:
    if t[0] < 0: break
    print(f"  levee {t[1]*1000:6.1f} mm  incl {t[2]:.1f} deg  dzg={t[3]} frac={t[4]} contact={t[5]}")

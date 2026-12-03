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


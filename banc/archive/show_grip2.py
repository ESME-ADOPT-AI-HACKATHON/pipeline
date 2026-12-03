import mujoco, mujoco.viewer, numpy as np, ik, sys, time
from gtune import m, d, SIDE, CIB, PO, bp, bn, contact_main, doigts, ouverte, js, sgn, ACT

dzg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.55
mode = sys.argv[5] if len(sys.argv) > 5 else "renforce"
JDE = {ACT[j]: j for j in js}

pg = PO + np.array([0.0, 0.0, dzg])
u = pg - bp(f"{SIDE}_shoulder_yaw_link"); u[2] = 0.0; u /= np.linalg.norm(u)
Rd = ik.repere(u)
ETAPES = [("montee", PO + np.array([0, sgn * 0.28, 0.25])),
          ("pre", pg + np.array([0, 0, 0.18])),
          ("descente", pg),
          ("levee", pg + np.array([0, 0, 0.15]))]

dd = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, dd, 0)
TP = ouverte()
for a, x in TP.items(): dd.qpos[m.jnt_qposadr[JDE[a]]] = x
mujoco.mj_forward(m, dd)
POSES = []
for lab, p in ETAPES:
    ep, er, it = ik.solve_ik6(m, dd, f"{SIDE}_tcp", p, Rd, js)
    POSES.append((lab, {ACT[j]: float(dd.qpos[m.jnt_qposadr[j]]) for j in js}))
    print(f"ik {lab:9} pos {ep*1000:6.1f} mm   orient {er:5.3f} rad   {it} iters")

contact_main(mode)
mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = m.key_ctrl[0]; mujoco.mj_forward(m, d)
GID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{CIB}_g")
SID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{SIDE}_tcp")
BID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, CIB)

with mujoco.viewer.launch_passive(m, d) as v:
    mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.012, 0.0, 0.0]), np.asarray(pg, float),
                        np.eye(3).flatten(), np.array([1.0, 0.2, 0.2, 0.9], np.float32))
    v.user_scn.ngeom = 1

    def phase(c, n, lab, pause=1.5):
        s, t = d.ctrl.copy(), d.ctrl.copy()
        for a, x in c.items(): t[a] = x
        for i in range(n):
            d.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
            mujoco.mj_step(m, d); v.sync(); time.sleep(0.004)
        t0 = time.time()
        while time.time() - t0 < pause:
            mujoco.mj_step(m, d); v.sync(); time.sleep(0.004)
        z = d.xmat[BID].reshape(3, 3)[:, 2]
        ct = {f"{bn(m.geom_bodyid[d.contact[k].geom1])}/{bn(m.geom_bodyid[d.contact[k].geom2])}"
              for k in range(d.ncon) if GID in (d.contact[k].geom1, d.contact[k].geom2)}
        print(f"  {lab:10} tcp {np.round(d.site_xpos[SID],3)}  {CIB} {np.round(bp(CIB),3)}"
              f"  incl {np.degrees(np.arccos(np.clip(z[2],-1,1))):5.1f}  {sorted(ct)[:3]}")

    phase({**TP, **doigts(0.0)}, 400, "ouverture")
    phase(POSES[0][1], 400, "montee")
    phase(POSES[1][1], 400, "pre")
    phase(POSES[2][1], 350, "descente", 2.5)
    phase(doigts(frac), 350, "fermeture", 2.5)
    phase(POSES[3][1], 400, "levee", 3.0)

contact_main(mode)
mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = m.key_ctrl[0]; mujoco.mj_forward(m, d)
GID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{CIB}_g")
SID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{SIDE}_tcp")
BID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, CIB)

with mujoco.viewer.launch_passive(m, d) as v:
    mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([0.012, 0.0, 0.0]), np.asarray(pg, float),
                        np.eye(3).flatten(), np.array([1.0, 0.2, 0.2, 0.9], np.float32))
    v.user_scn.ngeom = 1

    def phase(c, n, lab, pause=1.5):
        s, t = d.ctrl.copy(), d.ctrl.copy()
        for a, x in c.items(): t[a] = x
        for i in range(n):
            d.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
            mujoco.mj_step(m, d); v.sync(); time.sleep(0.004)
        t0 = time.time()
        while time.time() - t0 < pause:
            mujoco.mj_step(m, d); v.sync(); time.sleep(0.004)
        z = d.xmat[BID].reshape(3, 3)[:, 2]
        ct = {f"{bn(m.geom_bodyid[d.contact[k].geom1])}/{bn(m.geom_bodyid[d.contact[k].geom2])}"
              for k in range(d.ncon) if GID in (d.contact[k].geom1, d.contact[k].geom2)}
        print(f"  {lab:10} tcp {np.round(d.site_xpos[SID],3)}  {CIB} {np.round(bp(CIB),3)}"
              f"  incl {np.degrees(np.arccos(np.clip(z[2],-1,1))):5.1f}  {sorted(ct)[:3]}")

    phase({**TP, **doigts(0.0)}, 400, "ouverture")
    phase(POSES[0][1], 400, "montee")
    phase(POSES[1][1], 400, "pre")
    phase(POSES[2][1], 350, "descente", 2.5)
    phase(doigts(frac), 350, "fermeture", 2.5)
    phase(POSES[3][1], 400, "levee", 3.0)

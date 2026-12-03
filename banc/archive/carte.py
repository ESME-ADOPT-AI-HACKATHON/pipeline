import mujoco, numpy as np, tars as T
M, D = T.M, T.D
pl = T.plan("flacon")
side, po = pl["side"], pl["poses"]
mujoco.mj_resetDataKeyframe(M, D, 0)
JDE = {T.ACT[j]: j for j in T.BRAS[side]}
for a, x in po[2].items():
    D.qpos[M.jnt_qposadr[JDE[a]]] = x
for a, x in T.c_doigts(side, 0.0).items():
    D.qpos[M.jnt_qposadr[JDE.get(a, M.actuator_trnid[a, 0])]] = x
mujoco.mj_forward(M, D)
S = T.sid(f"{side}_tcp")
Rw, P0 = D.site_xmat[S].reshape(3, 3), D.site_xpos[S].copy()
GF = T.gid("flacon_g")
QA = M.jnt_qposadr[mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, "flacon_free")]
ft = np.zeros(6)
AX = np.arange(-0.04, 0.0401, 0.01)

print("degagement mini main->flacon, en mm, repere de la main")
print("        dy " + " ".join(f"{y*1000:+6.0f}" for y in AX))
best = (-9.9, None)
for dx in AX:
    L = []
    for dy in AX:
        D.qpos[QA:QA + 3] = P0 + Rw @ np.array([dx, dy, 0.0])
        mujoco.mj_forward(M, D)
        v = min(mujoco.mj_geomDistance(M, D, g, GF, 0.5, ft) for g in T.GMAIN[side])
        L.append(v)
        if v > best[0]: best = (v, (dx, dy))
    print(f"dx {dx*1000:+5.0f}   " + " ".join(f"{v*1000:+6.1f}" for v in L))
print(f"\nmeilleur {best[0]*1000:+.1f} mm en dx={best[1][0]*1000:+.0f} dy={best[1][1]*1000:+.0f} mm")

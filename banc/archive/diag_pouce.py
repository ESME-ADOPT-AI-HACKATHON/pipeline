import mujoco, numpy as np, tars as T
M, D, nbn = T.M, T.D, T.nbn
pl = T.plan("flacon")
side, TP, po = pl["side"], pl["TP"], pl["poses"]
mujoco.mj_resetDataKeyframe(M, D, 0); D.ctrl[:] = M.key_ctrl[0]; mujoco.mj_forward(M, D)

def pire():
    w, qui = 0.0, "-"
    for k in range(D.ncon):
        c = D.contact[k]
        b1, b2 = nbn(M.geom_bodyid[c.geom1]), nbn(M.geom_bodyid[c.geom2])
        if ("plateau" in (b1, b2)) and (side in b1 or side in b2) and c.dist < w:
            w, qui = c.dist, f"{b1}/{b2}"
    return w, qui

def rampe(c, n, tenue, lab):
    s, t = D.ctrl.copy(), D.ctrl.copy()
    for a, x in c.items(): t[a] = x
    w, qui = 0.0, "-"
    for i in range(n + tenue):
        D.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
        mujoco.mj_step(M, D)
        d0, q0 = pire()
        if d0 < w: w, qui = d0, q0
    print(f"  {lab:11} pire {w*1000:+7.2f} mm   {qui}")

rampe({**TP, **T.c_doigts(side, 0.0)}, 400, 100, "ouverture")
for i, p in enumerate(po[:3]):
    rampe(p, 350, 150, ("survol", "pre", "descente")[i])
rampe(po[3], 200, 150, "placement")
rampe(T.c_doigts(side, pl["ff"]), 350, 250, "fermeture")
rampe(po[4], 700, 300, "levee")

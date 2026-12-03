import mujoco, numpy as np, tars as T
M, D = T.M, T.D
pl = T.plan("flacon")
side, TP, po = pl["side"], pl["TP"], pl["poses"]
GF = T.gid("flacon_g")
NOMS = dict(zip(T.BOUTS[side], ("pouce", "index", "majeur")))
BF = T.bid("flacon")
ft = np.zeros(6)

mujoco.mj_resetDataKeyframe(M, D, 0); D.ctrl[:] = M.key_ctrl[0]; mujoco.mj_forward(M, D)

def rampe(c, n, tenue, lab):
    s, t = D.ctrl.copy(), D.ctrl.copy()
    for a, x in c.items(): t[a] = x
    mini = {v: 9.9 for v in NOMS.values()}
    for i in range(n + tenue):
        D.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
        mujoco.mj_step(M, D)
        for g, nom in NOMS.items():
            dd = mujoco.mj_geomDistance(M, D, g, GF, 0.5, ft)
            if dd < mini[nom]: mini[nom] = dd
    z = D.xmat[BF].reshape(3, 3)[:, 2]
    print(f"  {lab:11} " + "  ".join(f"{k} {v*1000:+7.1f}" for k, v in mini.items())
          + f"   incl {np.degrees(np.arccos(np.clip(z[2],-1,1))):5.1f}")

print(f"approche a {pl['fp']:.2f}, fermeture a {pl['ff']:.2f}")
print("  phase        distance mini bout de doigt -> flacon, en mm")
rampe({**TP, **T.c_doigts(side, 0.0)}, 400, 100, "ouverture")
for i, p in enumerate(po[:3]):
    rampe(p, 350, 150, ("survol", "pre", "descente")[i])
rampe(po[3], 200, 150, "placement")
rampe(T.c_doigts(side, pl["ff"]), 350, 250, "fermeture")
rampe(po[4], 700, 300, "levee")

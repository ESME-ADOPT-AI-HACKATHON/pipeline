"""Carte de portee : ou peut-on poser un compartiment pour que le bras y aille.

    python3 portee.py                      approche laterale, les deux poses
    python3 portee.py --approche epaule
    python3 portee.py --diam 0.050         garrot
    python3 portee.py --dzg 0.005

Les cases sont des positions de CENTRE D'OBJET, pas des positions de main : la
pose de main est calculee exactement comme dans tars.py, offset de TCP et marge
compris. Une case verte est donc une position de compartiment utilisable.

Une case n'est retenue que si la pose de descente ET la pose de saisie passent
toutes les deux, parce qu'une saisie atteignable par une descente impossible ne
sert a rien.

Symboles
    #   atteint proprement : moins de 2 mm, moins de 2 deg, aucune butee
    o   atteint mais une articulation est a moins de 3 deg d'une butee
    -   atteint de justesse : moins de 10 mm
    .   hors d'atteinte

Par symetrie mesuree gauche/droite, seul y >= 0 est balaye, avec le bras gauche.
"""
import sys
import numpy as np
import mujoco
import ik
import tars as T

M = T.M
SIDE = "left"


def arg(nom, defaut, conv=float):
    if nom in sys.argv:
        return conv(sys.argv[sys.argv.index(nom) + 1])
    return defaut


DIAM = arg("--diam", 0.036)
DZG = arg("--dzg", float(T.C.PRISE["dzg"]))
APPROCHE = arg("--approche", "lateral", str)
XS = np.arange(0.10, 0.3401, 0.04)
YS = np.arange(0.00, 0.2401, 0.04)
ZS = np.arange(0.72, 1.0001, 0.04)


def poses_prise(pobj):
    """(pose de descente, pose de saisie, orientation) pour un objet en pobj."""
    fp, etat = T.frac_prise(SIDE, DIAM)
    assert fp is not None, etat
    cp, _, sgy = T.main_a(SIDE, fp)
    c0, _, _ = T.main_a(SIDE, 0.0)
    pg = np.asarray(pobj, float) + np.array([0.0, 0.0, DZG])
    if APPROCHE == "epaule":
        u = pg - T.D.xpos[T.bid(f"{SIDE}_shoulder_yaw_link")]
        u = np.array([u[0], u[1], 0.0])
    else:
        u = np.array([0.0, -1.0, 0.0])
    u = u / np.linalg.norm(u)
    Rd = ik.repere_dessus(u) if APPROCHE == "dessus" else ik.repere(u)
    pd = pg + Rd @ (T.SITE[SIDE] - c0 + np.array([0.0, sgy * T.C.PRISE["marge"], 0.0]))
    pp = pg + Rd @ (T.SITE[SIDE] - cp)
    return pd, pp, Rd


def verdict(d, br, pobj):
    pd, pp, Rd = poses_prise(pobj)
    pire_p, pire_o, sat, qp = 0.0, 0.0, 0, None
    for p in (pd, pp):
        r = ik.solve(M, d, br, p, Rd, q_prec=qp)
        qp = r["q"]
        pire_p, pire_o = max(pire_p, r["ep"]), max(pire_o, r["er"])
        sat = max(sat, len(r["sat"]))
    if pire_p < 2e-3 and pire_o < np.radians(2.0):
        return ("#" if sat == 0 else "o"), pire_p
    if pire_p < 1e-2:
        return "-", pire_p
    return ".", pire_p


if __name__ == "__main__":
    d = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, d, 0)
    mujoco.mj_forward(M, d)
    br = ik.bras(M, SIDE)
    z_torse = float(d.xpos[T.bid("torso_link")][2])
    x_torse = float(d.xpos[T.bid("torso_link")][0])
    print(f"bras {SIDE}, diametre {DIAM*1000:.0f} mm, prise {DZG*1000:.0f} mm "
          f"au-dessus du centre, approche {APPROCHE}")
    print(f"torse a x={x_torse:.3f} z={z_torse:.3f} dans le monde\n")
    bons = []
    for z in ZS:
        print(f"  z = {z:.2f} m   (plateau a {z - z_torse:+.3f} du torse)")
        print("        y " + " ".join(f"{y:5.2f}" for y in YS))
        for x in XS:
            L = []
            for y in YS:
                mujoco.mj_resetDataKeyframe(M, d, 0)
                s, ep = verdict(d, br, np.array([x, y, z]))
                L.append(s)
                if s in "#o":
                    bons.append((x, y, z, s))
            print(f"  x {x:5.2f}  " + " ".join(f"{s:>5}" for s in L))
        print()
    if not bons:
        print("aucune case atteinte proprement : revoir l'approche ou la hauteur")
        sys.exit(0)
    A = np.array([[x, y, z] for x, y, z, s in bons])
    prop = [b for b in bons if b[3] == "#"]
    print(f"{len(bons)} cases atteintes, dont {len(prop)} sans aucune butee")
    print(f"enveloppe : x {A[:,0].min():.2f} a {A[:,0].max():.2f}, "
          f"y {A[:,1].min():.2f} a {A[:,1].max():.2f}, "
          f"z {A[:,2].min():.2f} a {A[:,2].max():.2f}")
    # meilleure rangee unique : le z qui offre le plus de y a x constant
    best = None
    for z in ZS:
        for x in XS:
            ys = sorted(y for xx, y, zz, s in bons if xx == x and zz == z)
            if ys and (best is None or len(ys) > len(best[2])):
                best = (x, z, ys)
    if best:
        x, z, ys = best
        print(f"\nmeilleure rangee unique : x = {x:.2f}, z = {z:.2f} "
              f"(soit plateau z = {z - z_torse:+.3f} du torse), "
              f"{len(ys)} compartiments de y = {min(ys):.2f} a {max(ys):.2f}")
        print(f"par symetrie, autant de l'autre cote : {2*len(ys)} compartiments "
              f"au total sur une rangee a x = {x:.2f}")

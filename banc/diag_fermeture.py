#!/usr/bin/env python3
"""Ou nait le contact mors/objet pendant la FERMETURE, et non pendant la descente.

    SCENE=scene_medicale.xml python3 diag_fermeture.py 8
    SCENE=scene_medicale.xml python3 diag_fermeture.py 1 8 9

marges.py s'arrete a la pre-ouverture : il mesure la descente avec la pince
ouverte a ouv_pre et ne referme jamais les mors. Un jeu positif sur toute la
descente ne dit donc rien du contact, qui nait apres.

Ce script fige le bras sur la pose de PRISE (pp, dernier point de la descente)
et referme la pince pas a pas en mesurant, par mj_geomDistance sur la geometrie
reelle, la distance de chaque patin a chaque geom de l'objet. Il en deduit :

    largeur reelle vue par les mors   a comparer au diam de la fiche
    decentrage objet / TCP            un seul mors pousse pendant 4x ce decalage
    penetration a l'ouverture commandee

Trois causes possibles sont separees, de la plus "modele" a la plus "solveur" :

    1. la pince est-elle symetrique autour du TCP, hors de toute trajectoire
    2. le TCP tombe-t-il sur le centre de l'objet a la pose de prise
    3. la fiche annonce-t-elle la bonne largeur

Ne modifie rien, ne joue aucune physique. Deux a trois secondes par case.

Les geoms VISUELS des mors ne sont pas mesures : mj_geomDistance convexifie un
mesh, et le mesh de mors du G1-D est creux, donc la distance renvoyee est
fausse de plusieurs millimetres. Un comptage de sommets montre quand meme que
le vrai mors entre dans la matiere environ 0.5 a 2 mm d'ouverture AVANT le
patin : les jeux de marges.py sont optimistes d'autant.
"""
import itertools
import sys
from dataclasses import asdict

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

m = T.M
d = mujoco.MjData(m)
ft = np.zeros(6)
gn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""


def geoms_corps(nom):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nom)
    assert b >= 0, f"corps {nom} introuvable"
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
            and m.geom_contype[g]]


def pose_bras(side, q, ouv):
    """Bras sur la pose donnee, pince a l'ouverture donnee. OUV_0 = 0 sur le
    G1-D, donc ouverture = qpos du mors 1 + qpos du mors 2."""
    h = T.MAINS[side]
    mujoco.mj_resetDataKeyframe(m, d, 0)
    if q is not None:
        for i, j in enumerate(T.BRAS[side]):
            d.qpos[m.jnt_qposadr[j]] = q[i]
    for ja in h.qadr:
        d.qpos[ja] = ouv / 2.0
    mujoco.mj_forward(m, d)


def plus_proche(gmain, gobj):
    best, qui = 1.0, ""
    for a in gmain:
        for g in gobj:
            x = mujoco.mj_geomDistance(m, d, a, g, 0.3, ft)
            if x < best:
                best, qui = x, gn(g)
    return best, qui


def axe_et_faces(side, ouv):
    """(axe local de fermeture dans le repere du site tcp, face interne du
    patin 1, face interne du patin 2). Les faces sont signees : leur somme est
    le biais de la pince autour du TCP, qui doit etre nul."""
    pads = [geoms_corps(f"{side}_dex1_finger_link_{n}")[0] for n in (1, 2)]
    s = T.sid(f"{side}_tcp")
    R, p = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    l = [R.T @ (d.geom_xpos[g] - p) for g in pads]
    k = int(np.argmax(np.abs(l[0] - l[1])))
    faces = []
    for g in pads:
        c, Rg, hs = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        v = [float((R.T @ (c + Rg @ (np.array(sg) * hs) - p))[k])
             for sg in itertools.product((-1, 1), repeat=3)]
        faces.append(min(v, key=abs))      # face tournee vers l'axe
    return k, faces[0], faces[1]


def une_case(kcase):
    nom = C.CASES[kcase]["nom"]
    pr = P.PRISES[nom]
    cible = P.pose_case(kcase, pr)
    pl = T.plan_prise(cible, asdict(pr), case=kcase)
    if not pl["ok"]:
        print(f"\ncase {kcase} {nom} : plan impossible, {pl['etat']}")
        return
    side = pl["side"]
    h = T.MAINS[side]
    ip = 2 + int(pl["ns"])
    q = pl["diag"][ip]["q"]
    ouv_pre = float(pl["ouv_pre"])
    ouv_ff = h.ouverture_de(pl["ff"])
    diam = float(pl["diam"])
    ser = pr.serrage or C.PRISE["serrage"]
    pads = {n: geoms_corps(f"{side}_dex1_finger_link_{n}") for n in (1, 2)}
    obj = geoms_corps(nom)

    print(f"\n=== case {kcase} {nom}, bras {side}, angle {pr.angle:.2f} deg, "
          f"{len(obj)} geoms d'objet")
    print(f"  diam annonce par la fiche   {diam*1000:7.2f} mm")
    print(f"  ouv_pre pendant la descente {ouv_pre*1000:7.2f} mm")
    print(f"  serrage {ser:.4f} soit       {ser*h.OUV_MAX*1000:7.2f} mm d'ouverture")
    print(f"  ouverture commandee a pp    {ouv_ff*1000:7.2f} mm  (ff = {pl['ff']:.4f})")

    # 1) symetrie de la pince autour du TCP, bras a la keyframe
    pose_bras(side, None, ouv_pre)
    k, f1, f2 = axe_et_faces(side, ouv_pre)
    print(f"\n  1) pince seule, bras a la keyframe, axe local {k}")
    print(f"     face interne du patin 1 {f1*1000:+8.3f} mm, patin 2 {f2*1000:+8.3f} mm")
    print(f"     biais autour du TCP     {(f1+f2)*1000:+8.3f} mm"
          f"   {'symetrique' if abs(f1+f2) < 5e-5 else 'ASYMETRIQUE'}")

    # 2) le TCP tombe-t-il sur le point visé
    pose_bras(side, q, ouv_pre)
    s = T.sid(f"{side}_tcp")
    R = d.site_xmat[s].reshape(3, 3)
    e = R.T @ (d.site_xpos[s] - (np.asarray(cible, float)
                                 + np.array([0.0, 0.0, pr.dzg])))
    print(f"\n  2) TCP moins point vise, repere du site : "
          f"fermeture {e[k]*1000:+.3f} mm, norme {np.linalg.norm(e)*1000:.3f} mm")
    print(f"     erreur d'IK a pp {pl['diag'][ip]['ep']*1000:.3f} mm, "
          f"orientation {np.degrees(pl['diag'][ip]['er']):.3f} deg")

    # 3) fermeture pas a pas
    print(f"\n  3) fermeture, distance patin / objet")
    print(f"     {'ouv_mm':>8}{'patin1':>9}{'patin2':>9}   geom le plus proche")
    pts = []
    for ouv in np.arange(ouv_pre, max(0.0, ouv_ff - 0.004) - 1e-9, -0.0010):
        pose_bras(side, q, ouv)
        d1, n1 = plus_proche(pads[1], obj)
        d2, n2 = plus_proche(pads[2], obj)
        pts.append((ouv, d1, d2))
        print(f"     {ouv*1000:8.2f}{d1*1000:9.2f}{d2*1000:9.2f}   "
              f"{n1 if d1 <= d2 else n2}")

    A = np.array(pts)

    def seuil(col):
        o, v = A[:, 0], A[:, col]
        neg = np.nonzero(v <= 0)[0]
        if len(neg) == 0:
            return None
        i = neg[0]
        if i == 0:
            return float(o[0])
        return float(o[i - 1] + (o[i] - o[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))

    c1, c2 = seuil(1), seuil(2)
    print("\n  bilan")
    for n, c in ((1, c1), (2, c2)):
        print(f"     patin {n} touche a une ouverture de "
              + (f"{c*1000:.2f} mm" if c is not None else "jamais sur la plage"))
    if c1 is None or c2 is None:
        return
    larg = (c1 + c2) / 2.0
    # un decalage t de l'objet vers le patin 2 avance son contact de 2t et
    # retarde celui du patin 1 de 2t : l'ecart des deux seuils vaut 4t.
    t = (c1 - c2) / 4.0
    print(f"     largeur reelle vue par les mors {larg*1000:7.2f} mm"
          f"   fiche {diam*1000:.2f} mm, ecart {(larg-diam)*1000:+.2f} mm")
    print(f"     decentrage objet / TCP          {abs(t)*1000:7.2f} mm vers le "
          f"patin {'1' if t > 0 else '2'}, un seul patin pousse pendant "
          f"{abs(c1-c2)*1000:.2f} mm d'ouverture")
    print(f"     penetration a l'ouverture commandee {(larg-ouv_ff)*1000:+7.2f} mm"
          f" au total, {(larg-ouv_ff)/2*1000:+.2f} mm par mors")


if __name__ == "__main__":
    cases = [int(a) for a in sys.argv[1:] if not a.startswith("-")] or [8]
    print(f"scene {T.SCENE}, pilote {T.MAINS['left'].nom}")
    for kc in cases:
        une_case(kc)

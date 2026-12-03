#!/usr/bin/env python3
"""Marge de prise par case, MESUREE sur la geometrie reelle.

    python3 marges.py
    SCENE=scene_medicale.xml python3 marges.py

Pour chaque case : taille de la case, ouverture de la pince pendant la
descente et ce qui la limite, puis deux distances minimales mesurees sur toute
la descente, de la pre-descente a la prise :

    patin/plateau   les mors ne doivent jamais toucher le fond ni une paroi
    patin/objet     le jeu reel entre chaque mors et l'objet

Le jeu est mesure et non calcule : la largeur de prise d'une fiche ne dit rien
des anneaux et des lames des ciseaux, plus larges que les 12 mm du point de
prise. Annonces 18.6 mm par le calcul, il en restait reellement 6.4.

Verdict sur le jeu reel, seuils dans prendre.CONFORT : confortable, serre,
au poil, impossible. Ne modifie rien. Une a deux secondes par case, chaque
trajectoire est planifiee.
"""
from dataclasses import asdict

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

m = T.M
d = mujoco.MjData(m)
ft = np.zeros(6)
nb = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
PLATEAU = [g for g in range(m.ngeom)
           if nb(m.geom_bodyid[g]) == "plateau" and m.geom_contype[g]]


def mesure(k):
    nom = C.CASES[k]["nom"]
    pr = P.PRISES[nom]
    pl = T.plan_prise(P.pose_case(k, pr), asdict(pr), case=k)
    if not pl["ok"]:
        return None, pl["etat"]
    side = pl["side"]
    h = T.MAINS[side]
    x = h.serrer_a(min(0.094, pl["ouv_pre"]))[0]
    q = h.q_de(0.0 if x is None else x)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nom)
    obj = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
    ip = 2 + int(pl["ns"])
    dp = do = 1.0
    for dg in pl["diag"][1:ip + 1]:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for a, j in enumerate(T.BRAS[side]):
            d.qpos[m.jnt_qposadr[j]] = dg["q"][a]
        for ja in h.qadr:
            d.qpos[ja] = q
        mujoco.mj_forward(m, d)
        for gp in h.bouts:
            for g in PLATEAU:
                dp = min(dp, mujoco.mj_geomDistance(m, d, gp, g, 0.2, ft))
            for g in obj:
                do = min(do, mujoco.mj_geomDistance(m, d, gp, g, 0.2, ft))
    return (dp, do), None


def verdict(j):
    K = P.CONFORT
    return ("confortable" if j >= K["confortable"] else
            "serre" if j >= K["serre"] else
            "au poil" if j >= K["au_poil"] else
            "TOUCHE L OBJET" if j < 0 else "impossible")


print(f"  {'case':<5}{'objet':<22}{'type':<9}{'case mm':>11}{'ouv':>7}"
      f"{'limite':>9}{'patin/plateau':>15}{'patin/objet':>13}  verdict")
for k in sorted(C.CASES):
    r = P.marges(k)
    u, v = r["taille"]
    tete = (f"  {k:<5}{r['nom']:<22}{'modele' if r['modele'] else 'cylindre':<9}"
            f"{u*1000:5.0f}x{v*1000:<5.0f}{r['ouv']*1000:7.1f}{r['limite']:>9}")
    res, err = mesure(k)
    if res is None:
        print(tete + f"   plan impossible : {err}")
        continue
    dp, do = res
    alerte = "   PAROI TOUCHEE" if dp < 0 else ""
    print(tete + f"{dp*1000:13.1f}mm{do*1000:11.1f}mm  {verdict(do)}{alerte}")
print("\n  distances minimales sur la descente, de la pre-descente a la prise")
print("  limite = case : la pince s'ouvre jusqu'a GARDE_PAROI des parois ;")
print("           pince : elle est a son ouverture maximale.")

#!/usr/bin/env python3
"""Le bras arrive-t-il vraiment au point de prise, et contre quoi bute-t-il ?

    SCENE=scene_medicale.xml python3 diag_descente.py 8
    SCENE=scene_medicale.xml python3 diag_descente.py 1 4 5 6 7 8 9

marges.py et diag_fermeture.py raisonnent sur les poses NOMINALES du plan. Ils
ne disent rien de la trajectoire reellement jouee. Ce script joue la vraie
sequence, physique comprise, et releve apres chaque rampe :

    tcp_z        hauteur reelle du TCP
    z_plan       hauteur commandee par l'etape correspondante
    retard       la difference, cad de combien le bras est en retard
    ouv          ouverture reellement mesuree de la pince
    plateau      penetration maxi patin / plateau, avec le geom touche
    objet        penetration maxi patin / objet

Un bras bloque se lit en une colonne : tcp_z se fige pendant que z_plan
continue de descendre, et `retard` enfle jusqu'a la hauteur de l'obstacle.

Ne modifie rien. Une a deux secondes par case.
"""
import dataclasses
import sys

import mujoco
import numpy as np

import config as C
import pilote_corps
import prendre as P
import tars as T

m, D = T.M, T.D
bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
gn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""


def etiquettes(ns, n_app):
    """Nom lisible de chaque rampe jouee par tars.executer."""
    e = {i: "approche" for i in range(n_app)}
    e[n_app] = "po[0] depart"
    e[n_app + 1] = "e_pre, haut de descente"
    for i in range(ns):
        e[n_app + 2 + i] = f"descente {i+1}/{ns}"
    e[n_app + 2 + ns] = "pp, POINT DE PRISE"
    e[n_app + 3 + ns] = "FERMETURE"
    for i in range(ns):
        e[n_app + 4 + ns + i] = f"levee {i+1}/{ns}"
    e[n_app + 4 + 2 * ns] = "fin"
    return e


def une_case(k, tout=False):
    nom = C.CASES[k]["nom"]
    pr = P.PRISES[nom]
    cible = P.pose_case(k, pr)
    pl = T.plan_prise(cible, dataclasses.asdict(pr), case=k)
    if not pl["ok"]:
        print(f"\ncase {k} {nom} : plan impossible, {pl['etat']}")
        return
    pl["case"] = k
    side, ns = pl["side"], int(pl["ns"])
    h = T.MAINS[side]
    s = T.sid(f"{side}_tcp")
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nom)
    pads = [g for g in range(m.ngeom)
            if bn(m.geom_bodyid[g]).startswith(f"{side}_dex1_finger")
            and m.geom_contype[g]]
    vise = np.asarray(cible, float) + np.array([0.0, 0.0, pr.dzg])
    ze = [e[2] for e in pl["etapes"]]

    c = pilote_corps.corps(m, D, vue=False)
    vraie, n, rows = c.rampe, [0], []

    def rampe(cibles, nn, tenue=0):
        vraie(cibles, nn, tenue)
        mur, murq, obj = 0.0, "", 0.0
        for i in range(D.ncon):
            ct = D.contact[i]
            for g, a in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                if g not in pads:
                    continue
                q, p = bn(m.geom_bodyid[a]), -float(ct.dist)
                if q == "plateau" and p > mur:
                    mur, murq = p, gn(a)
                elif q == nom and p > obj:
                    obj = p
        rows.append((n[0], D.site_xpos[s][2], h.mesure(), mur, murq, obj))
        n[0] += 1

    c.rampe = rampe
    r = T.executer(pl, vue=False, objet=nom, corps=c)
    n_app = len(rows) - (2 * ns + 5)
    lab = etiquettes(ns, n_app)
    # hauteur commandee par rampe. L'approche n'a pas de cible cartesienne,
    # la fermeture ne bouge pas le bras : les deux restent a None.
    zc = [None] * n_app + ze[:2 + ns + 1] + [None] + ze[3 + ns:] + [ze[-1]]

    print(f"\n=== case {k} {nom}, bras {side}, {n_app} rampes d'approche")
    print(f"  point de prise vise z = {vise[2]*1000:.2f} mm, "
          f"ouverture de descente {pl['ouv_pre']*1000:.2f} mm")
    print(f"  {'i':>4}  {'etape':24}{'tcp_z':>9}{'z_plan':>9}{'retard':>9}"
          f"{'ouv':>8}{'plateau':>9}{'objet':>8}  geom")
    for i, z, ouv, mur, murq, obj in rows:
        if not tout and i < n_app - 4:
            continue
        zz = zc[i] if i < len(zc) and zc[i] is not None else None
        print(f"  {i:4d}  {lab.get(i,''):24}{z*1000:9.2f}"
              f"{(f'{zz*1000:.2f}' if zz else '-'):>9}"
              f"{(f'{(z-zz)*1000:+.2f}' if zz else '-'):>9}"
              f"{ouv*1000:8.2f}{mur*1000:9.2f}{obj*1000:8.2f}  {murq}")
    zf = rows[n_app + 2 + ns][1]
    print(f"  bilan : TCP a pp = {zf*1000:.2f} mm contre {vise[2]*1000:.2f} vise, "
          f"soit {(zf-vise[2])*1000:+.2f} mm")
    print(f"          etat {r['etat']}, {r['pts']} contacts sur l'objet, "
          f"touche {r['touche']}, levee {r['levee']*1000:.2f} mm")


if __name__ == "__main__":
    tout = "--tout" in sys.argv
    cases = [int(a) for a in sys.argv[1:] if not a.startswith("-")] or [8]
    print(f"scene {T.SCENE}")
    for kc in cases:
        une_case(kc, tout)

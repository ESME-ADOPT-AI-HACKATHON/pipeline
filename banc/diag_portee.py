#!/usr/bin/env python3
"""Pourquoi un point de passage rate : portee, enchainement ou evitement.

    python3 diag_portee.py 8                 une case
    python3 diag_portee.py                   les neuf
    SCENE=scene_medicale.xml python3 diag_portee.py 9

voir_traj.py --muet dit QUE ca rate, pas POURQUOI. ik.solve melange trois
termes dans son score : l'erreur de pose, la continuite avec le point
precedent (w_prec sur le saut articulaire) et la penetration dans le robot
(w_coll, 50 par metre, qui domine tout le reste). Un point peut donc rater
alors que le bras l'atteint tres bien, simplement parce qu'une autre solution
etait mieux notee.

Chaque point est donc resolu quatre fois :

    chaine      comme plan_prise, graine = solution du point precedent
    seul        graine fraiche, sans contrainte de continuite
    sans evit.  graine fraiche et sans terme de penetration
    chaine-     chaine, mais sans terme de penetration

Lecture :
    les quatre ratent             le bras n'atteint pas ce point, c'est la
                                  portee. Baisser TRANSIT, rapprocher la case,
                                  ou accepter de perdre cette case.
    seul passe, chaine rate       probleme d'enchainement : la solution du
                                  point precedent est dans une branche d'ou on
                                  ne revient pas. Jouer sur l'ordre des points
                                  ou sur saut_max.
    sans evit. passe, seul rate   c'est l'evitement de collision qui ecarte la
                                  bonne solution. Regarder ou le bras touche.
    tout passe                    rien a corriger.

Ne modifie rien. Compter une a deux minutes par case : chaque point est resolu
quatre fois et ik.solve essaie jusqu'a huit graines. Preferer une case a la
fois sur celles qui ratent, plutot que les neuf.
"""
import os
import sys

import numpy as np
import mujoco

import config as C
import ik
import prendre as P
import tars as T

SEUIL = 0.001      # au-dela, le point est compte comme rate (tolp de ik.solve)


def contraintes(pl):
    """(Rd, axe) de chaque point, tels que plan_prise les pose : le point de
    transit n'a que l'axe des doigts contraint, tous les autres ont
    l'orientation complete."""
    n = len(pl["etapes"])
    bas = np.array([0.0, 0.0, -1.0])
    return [(None, (ik.AX_DOIGTS, bas))] + [(pl["Rd"], None)] * (n - 1)


def neuf(side, pl):
    """MjData remis a la T-pose du plan, pour une resolution sans historique."""
    dd = mujoco.MjData(T.M)
    mujoco.mj_resetDataKeyframe(T.M, dd, 0)
    jde = {T.ACT[j]: j for j in T.BRAS[side]}
    for a, x in pl["TP"].items():
        dd.qpos[T.M.jnt_qposadr[jde[a]]] = x
    mujoco.mj_forward(T.M, dd)
    return dd


def sonder(k):
    nom = C.CASES[k]["nom"]
    pr = P.PRISES[nom]
    pos = P.pose_case(k, pr)
    if pos is None:
        print(f"case {k} {nom} : introuvable")
        return
    from dataclasses import asdict
    pl = T.plan_prise(pos, asdict(pr), case=k)
    if not pl["ok"]:
        print(f"case {k} {nom} : {pl['etat']}")
        return
    side, ctr = pl["side"], contraintes(pl)
    br = ik.bras(T.M, side)
    i_prise = 2 + int(pl["ns"])

    lignes, pires = [], [0.0, 0.0, 0.0, 0.0]
    qp_sans = None
    dd_ch = neuf(side, pl)
    for i, (p, (Rdi, axi)) in enumerate(zip(pl["etapes"], ctr)):
        e_ch = pl["diag"][i]["ep"]
        dd = neuf(side, pl)
        e_seul = ik.solve(T.M, dd, br, p, Rd=Rdi, axe=axi,
                          q_prec=None, eviter=side)["ep"]
        dd = neuf(side, pl)
        e_sans = ik.solve(T.M, dd, br, p, Rd=Rdi, axe=axi,
                          q_prec=None, eviter=None)["ep"]
        r = ik.solve(T.M, dd_ch, br, p, Rd=Rdi, axe=axi,
                     q_prec=qp_sans, eviter=None)
        e_chs, qp_sans = r["ep"], r["q"]
        for j, e in enumerate((e_ch, e_seul, e_sans, e_chs)):
            pires[j] = max(pires[j], e)
        role = ("transit" if i == 0 else "pre-desc" if i == 1 else
                "PRISE" if i == i_prise else
                "descente" if i < i_prise else "levee")
        if max(e_ch, e_seul, e_sans, e_chs) > SEUIL:
            lignes.append((i, role, e_ch, e_seul, e_sans, e_chs))

    print(f"\ncase {k} {nom}, bras {side}, {len(pl['etapes'])} points")
    if not lignes:
        print("  tous les points sous 1 mm dans les quatre modes")
    else:
        print(f"  {'#':>3} {'role':10}{'chaine':>9}{'seul':>9}"
              f"{'sans evit':>11}{'chaine-':>9}   (mm)")
        for i, role, a, b, c, dsc in lignes:
            print(f"  {i:>3} {role:10}{a*1000:9.1f}{b*1000:9.1f}"
                  f"{c*1000:11.1f}{dsc*1000:9.1f}")
    pc, ps, pv, pcs = [x * 1000 for x in pires]
    print(f"  pires : chaine {pc:.1f}  seul {ps:.1f}  sans evit {pv:.1f}  "
          f"chaine- {pcs:.1f} mm")
    if pc <= 1.0:
        diag = "rien a corriger"
    elif ps > 1.0 and pv > 1.0:
        diag = "PORTEE : le bras n'atteint pas ces points, meme isolement"
    elif ps > 1.0 and pv <= 1.0:
        diag = "EVITEMENT : la penetration ecarte la bonne solution"
    elif pcs <= 1.0:
        diag = "ENCHAINEMENT plus EVITEMENT : les deux termes ensemble"
    else:
        diag = "ENCHAINEMENT : la graine du point precedent pique la solution"
    print(f"  --> {diag}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    cases = [int(args[0])] if args else sorted(C.CASES)
    print(f"scene {os.environ.get('SCENE', 'scene_tars.xml')}, "
          f"seuil {SEUIL*1000:.0f} mm")
    for k in cases:
        sonder(k)


if __name__ == "__main__":
    main()

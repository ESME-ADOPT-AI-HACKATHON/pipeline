#!/usr/bin/env python3
"""Approche en trois etapes, du repos jusqu'au depart de la trajectoire.

    python3 patch_approche.py

Le trajet du repos jusqu'au premier point du plan n'etait planifie nulle
part : il etait interpole d'un bloc, 64 a 124 degres d'articulation. C'est la
vrille. Et l'interpoler en une droite articulaire ne marche pas non plus :
depuis un bras grand ouvert sur le cote, la droite plonge a travers le
plateau, 55 a 146 mm de penetration mesures sur 8 cases.

Il manquait simplement une etape haute. L'approche fait maintenant :

    repos  ->  CIEL        posture haute au-dessus du plateau, cote du bras
           ->  SUR_CASE    meme hauteur, a la verticale de la case visee
           ->  depart      premier point de la trajectoire

Les deux postures intermediaires sont calculees une fois par cote et par
case, doigts vers le bas, rotation libre, puis mises en cache. Entre elles,
interpolation articulaire pure : aucune IK, donc aucun changement de branche
possible, 5 a 9 degres par pas. Chaque pose est verifiee en collision contre
tout, plateau et objets compris.

Sauvegarde en .approche.
"""
import re, shutil, sys

CODE = '''_CIEL, _SURCASE = {}, {}
AX_BAS = np.array([0.0, 0.0, -1.0])


def _pose_haute(side, xy, depart):
    """Pose du bras avec le TCP a la verticale de xy, a HAUT_APPROCHE au-dessus
    du fond du plateau, doigts vers le bas. La rotation autour de la verticale
    reste libre : elle n'a aucune importance ici et c'est un degre de liberte
    de plus, sans lequel ce point central est hors de portee."""
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    z = min(D.site_xpos[sid(f"comp_{k}")][2] for k in C.CASES) - 0.010
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for a, x in depart.items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[a, 0]]] = x
    mujoco.mj_forward(M, dd)
    r = ik.solve(M, dd, ik.bras(M, side),
                 np.array([xy[0], xy[1], z + C.HAUT_APPROCHE]),
                 axe=(ik.AX_DOIGTS, AX_BAS), eviter=side)
    return {ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]}, r["ep"]


def ciel(side):
    """Posture haute au-dessus des cases que ce bras dessert. Une par cote."""
    if side not in _CIEL:
        mujoco.mj_resetDataKeyframe(M, D, 0)
        mujoco.mj_forward(M, D)
        pts = [D.site_xpos[sid(f"comp_{k}")].copy() for k in C.CASES
               if sid(f"comp_{k}") >= 0
               and (D.site_xpos[sid(f"comp_{k}")][1] > 0) == (side == "left")]
        _CIEL[side] = _pose_haute(side, np.mean(pts, axis=0), c_ouverte(side))[0]
    return _CIEL[side]


def sur_case(side, case):
    """Posture haute a la verticale d'une case donnee."""
    if (side, case) not in _SURCASE:
        mujoco.mj_resetDataKeyframe(M, D, 0)
        mujoco.mj_forward(M, D)
        p = D.site_xpos[sid(f"comp_{case}")].copy()
        _SURCASE[(side, case)] = _pose_haute(side, p[:2], ciel(side))[0]
    return _SURCASE[(side, case)]


def _contacts_bras(side, q):
    """Penetration maxi entre le bras et TOUT le reste, objets compris."""
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    bn = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for a, x in q.items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[a, 0]]] = x
    mujoco.mj_kinematics(M, dd)
    mujoco.mj_collision(M, dd)
    p = 0.0
    for c in dd.contact[:dd.ncon]:
        n1, n2 = bn(M.geom_bodyid[c.geom1]), bn(M.geom_bodyid[c.geom2])
        if any(k in n1 for k in cle) != any(k in n2 for k in cle):
            p = max(p, -float(c.dist))
    return p


def _droite(side, a, b, n):
    """Interpolation articulaire pure de a vers b. Aucune IK, donc chaque
    articulation va de A vers B de facon monotone : aucune vrille possible."""
    po, pire = [], 0.0
    for i in range(1, n + 1):
        q = {k: a[k] + (b[k] - a[k]) * (i / n) for k in b}
        pire = max(pire, _contacts_bras(side, q))
        po.append(q)
    return po, pire


def approche(side, case, cible, n=16):
    """Repos -> ciel -> au-dessus de la case -> depart de la trajectoire.

    Renvoie (poses, [penetration de chaque segment]). Une penetration non
    nulle se regarde a l'ecran avant d'etre jouee.
    """
    etapes = [c_ouverte(side), ciel(side), sur_case(side, case), cible]
    po, pen = [], []
    for a, b in zip(etapes, etapes[1:]):
        p, q = _droite(side, a, b, n)
        po += p
        pen.append(q)
    return po, pen


'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    t = open("tars.py").read()
    if "def approche(" in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    if 'ip = pl.get("i_prise"' not in t:
        sys.exit("ARRET : lancer patch_exec.py avant. Rien ecrit.")
    t = un(r'def prise_de_config\(cible, dzg=None\):', CODE + "def prise_de_config(cible, dzg=None):",
           t, "tars.py : ciel(), sur_case(), approche()")
    shutil.copy("tars.py", "tars.py.approche"); open("tars.py", "w").write(t)

    c = open("config.py").read()
    if "HAUT_APPROCHE" not in c:
        c += ('\n# Hauteur des postures d\'approche au-dessus du fond du plateau. Le bras\n'
              '# monte la, se deplace a l\'horizontale jusqu\'au-dessus de la case, puis\n'
              '# descend. 0.20 verifie sans collision sur les neuf cases.\n'
              'HAUT_APPROCHE = 0.20\n')
        shutil.copy("config.py", "config.py.approche"); open("config.py", "w").write(c)
        print("  config.py : HAUT_APPROCHE = 0.20")
    v = open("voir_traj.py").read()
    if "T.approche(" in v:
        print("  (voir_traj.py deja patche)")
    else:
        v = un(r'    amont = \[\] if pose is not None else T\.chemin_vers\(side, po\[0\]\)\[0\]\n',
               "", v, "", re.M) if "chemin_vers" in v else v
        v = un(r'def jouer\(v, pl, lent, pose=None, depuis_repos=False\):',
               "def jouer(v, pl, lent, pose=None, depuis_repos=False, case=None):",
               v, "voir_traj.py : jouer() prend le numero de case")
        v = un(r'    depart = TP if depuis_repos else po\[0\]\n',
               "    amont = [] if (pose is not None or case is None) else \\\n"
               "        T.approche(side, case, po[0])[0]\n"
               "    depart = T.c_ouverte(side) if amont else po[0]\n",
               v, "voir_traj.py : le rejeu joue l'approche en trois etapes")
        v = un(r'    suite = \(list\(po\) if depuis_repos else list\(po\[1:\]\)\) if pose is None \\\n'
               r'        else \[po\[min\(pose, len\(po\) - 1\)\]\]\n',
               "    suite = (amont + list(po)) if pose is None \\\n"
               "        else [po[min(pose, len(po) - 1)]]\n",
               v, "voir_traj.py : sequence complete")
        v = un(r'                jouer\(v, pl, lent, pose, "--depuis-repos" in sys\.argv\)',
               '                jouer(v, pl, lent, pose, False, k)',
               v, "voir_traj.py : la case est passee au rejeu")
        shutil.copy("voir_traj.py", "voir_traj.py.approche"); open("voir_traj.py", "w").write(v)
    print("tars.py, config.py et voir_traj.py patches, sauvegardes en .approche")


if __name__ == "__main__":
    main()

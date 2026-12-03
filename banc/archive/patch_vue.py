#!/usr/bin/env python3
"""Fait demarrer le rejeu sur le premier point du plan.

    python3 patch_vue.py

voir_traj.py partait de la posture de repos et interpolait d'un bloc jusqu'au
premier point du plan, soit 64 a 124 degres d'articulation selon la case. Ce
segment n'est planifie nulle part : c'est lui qu'on voyait vriller, pas la
trajectoire.

Le rejeu place maintenant le bras directement sur le premier point et joue le
plan. C'est ce qu'on veut inspecter. Pour revoir le bond depuis le repos, avec
son defaut, ajouter --depuis-repos.

Sauvegarde en .vue.
"""
import re, shutil, sys

JOUER = '''def jouer(v, pl, lent, pose=None, depuis_repos=False):
    """Rejoue les poses du plan en rampe douce, sans physique : on regarde la
    geometrie, pas la dynamique. La physique, c'est prendre.py qui la fait.

    Par defaut le bras est pose directement sur le premier point du plan. Le
    trajet depuis la posture de repos n'est pas planifie, c'est 64 a 124
    degres d'articulation franchis d'un bloc, et le montrer donne une vrille
    qui n'est pas celle de la trajectoire. --depuis-repos le remet.
    """
    side, TP, po = pl["side"], pl["TP"], pl["poses"]
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    JDE = {T.ACT[j]: j for j in T.BRAS[side]}
    depart = TP if depuis_repos else po[0]
    for a, x in depart.items():
        T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = x
    mujoco.mj_forward(T.M, T.D)
    suite = (list(po) if depuis_repos else list(po[1:])) if pose is None \\
        else [po[min(pose, len(po) - 1)]]
    dt = 0.012 if lent else 0.004
    prec = dict(depart)
    for cible in suite:
        n = 40 if lent else 14
        for s in range(1, n + 1):
            for a, x in cible.items():
                q = prec.get(a, x) + (x - prec.get(a, x)) * s / n
                T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = q
            mujoco.mj_forward(T.M, T.D)
            if v is not None:
                v.sync(); time.sleep(dt)
        prec = dict(cible)
'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    s = open("voir_traj.py").read()
    if "depuis_repos" in s:
        sys.exit("ARRET : voir_traj.py deja patche. Rien ecrit.")
    s = un(r'def jouer\(v, pl, lent, pose=None\):.*?\n        prec = dict\(cible\)\n',
           JOUER, s, "voir_traj.py : rejeu depuis le premier point du plan")
    s = un(r'                jouer\(v, pl, lent, pose\)',
           '                jouer(v, pl, lent, pose, "--depuis-repos" in sys.argv)',
           s, "voir_traj.py : option --depuis-repos")
    shutil.copy("voir_traj.py", "voir_traj.py.vue"); open("voir_traj.py", "w").write(s)
    print("voir_traj.py patche, sauvegarde en .vue")


if __name__ == "__main__":
    main()

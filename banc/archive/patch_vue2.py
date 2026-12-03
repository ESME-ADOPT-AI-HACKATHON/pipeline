#!/usr/bin/env python3
"""Rend le rejeu observable : pince animee, vitesse par phase, pauses.

    python3 patch_vue2.py

Deux defauts.

1. jouer() ne commandait jamais la pince : elle restait a l'ouverture de la
   keyframe du debut a la fin. Il n'y avait donc aucune saisie a voir. Elle
   est maintenant pilotee comme dans l'execution : pre-ouverte a diametre
   plus 12 mm pendant toute l'approche et la descente, puis fermee au point
   de prise, puis tenue pendant la levee.

2. Une seule vitesse pour tout. L'approche, qui est un grand deplacement sans
   interet, passait a la meme cadence que la descente, qui est ce qu'on veut
   examiner. Chaque phase a maintenant sa vitesse : approche rapide, descente
   et prise au ralenti.

Nouvelles options :
    --pause     attend une touche entre chaque phase
    --vitesse X multiplie toutes les durees par X (2 = deux fois plus lent)

Sauvegarde en .vue2.
"""
import re, shutil, sys

JOUER = '''def _doigts(side, x):
    """qpos des deux mors pour un taux de fermeture x, pour le rejeu
    cinematique : jouer() n'avance pas la physique, donc on ecrit la position
    des articulations et pas une consigne d'actionneur."""
    h = T.MAINS[side]
    return {T.M.jnt_qposadr[T.M.actuator_trnid[a, 0]]: q
            for a, q in h.consignes(x).items()}


def jouer(v, pl, lent, pose=None, depuis_repos=False, case=None):
    """Rejoue l'approche puis la trajectoire, pince animee.

    Sans physique : on regarde la geometrie et le geste. La prise reelle, avec
    contacts et levee mesuree, c'est prendre.py qui la fait.
    """
    side, po = pl["side"], pl["poses"]
    ip = pl.get("i_prise", 2 + int(pl["ns"]))
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    JDE = {T.ACT[j]: j for j in T.BRAS[side]}
    amont = [] if (pose is not None or case is None) else T.approche(side, case, po[0])[0]
    depart = T.c_ouverte(side) if amont else po[0]
    for a, x in depart.items():
        T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = x

    # pince pre-ouverte : diametre de l'objet plus 12 mm, comme a l'execution
    h = T.MAINS[side]
    x_pre = h.serrer_a(min(h.OUV_MAX - 0.001, pl.get("diam", 0.0) + 0.012))[0] \\
        if hasattr(h, "OUV_MAX") and pl.get("diam") else 0.0
    x_pre = x_pre if x_pre is not None else 0.0
    for adr, q in _doigts(side, x_pre).items():
        T.D.qpos[adr] = q
    mujoco.mj_forward(T.M, T.D)

    if pose is not None:
        for a, x in po[min(pose, len(po) - 1)].items():
            T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = x
        mujoco.mj_forward(T.M, T.D)
        if v is not None:
            v.sync()
        return

    k = 1.0
    if "--vitesse" in sys.argv:
        k = float(sys.argv[sys.argv.index("--vitesse") + 1])
    pause = "--pause" in sys.argv
    base = 1.0 if lent else 0.35
    na, nd = len(amont), len(po)

    def phase(nom, suite, pas, dt, fermeture=None):
        if not suite:
            return
        print(f"    >> {nom}")
        if pause:
            input("       entree pour jouer cette phase...")
        prec = {a: float(T.D.qpos[T.M.jnt_qposadr[JDE[a]]]) for a in JDE}
        for i, cible in enumerate(suite):
            for s in range(1, pas + 1):
                for a, x in cible.items():
                    q = prec[a] + (x - prec[a]) * s / pas
                    T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = q
                if fermeture is not None:
                    t = (i + s / pas) / max(1, len(suite))
                    for adr, q in _doigts(side, fermeture[0] + (fermeture[1]
                                          - fermeture[0]) * t).items():
                        T.D.qpos[adr] = q
                mujoco.mj_forward(T.M, T.D)
                if v is not None:
                    v.sync()
                    time.sleep(dt * k)
            prec = dict(cible)

    phase(f"approche, {na} poses", amont, int(10 * base) + 2, 0.010)
    phase("transit au-dessus de la case", po[:1], int(30 * base) + 4, 0.016)
    phase("descente dans la case", po[1:ip], int(30 * base) + 4, 0.016)
    phase("FERMETURE de la pince", [po[ip]] * 3, int(40 * base) + 6, 0.020,
          fermeture=(x_pre, pl["ff"]))
    phase("levee", po[ip + 1:], int(30 * base) + 4, 0.016)
    print("    >> fin")
'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    v = open("voir_traj.py").read()
    if "_doigts(" in v:
        sys.exit("ARRET : voir_traj.py deja patche. Rien ecrit.")
    v = un(r'def jouer\(v, pl, lent, pose=None, depuis_repos=False, case=None\):.*?\n        prec = dict\(cible\)\n',
           JOUER, v, "voir_traj.py : pince animee, vitesse par phase, pauses")
    v = un(r'                jouer\(v, pl, lent, pose, False, k\)',
           '                jouer(v, pl, lent, pose, False, k)', v, "voir_traj.py : appel inchange")
    shutil.copy("voir_traj.py", "voir_traj.py.vue2"); open("voir_traj.py", "w").write(v)

    # plan_prise doit renvoyer le diametre, pour la pre-ouverture
    t = open("tars.py").read()
    if '"diam": pr' not in t and "diam=pr[" not in t:
        t = un(r'    return dict\(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,',
               '    return dict(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,\n'
               '                diam=pr["diam"],', t, "tars.py : le plan renvoie le diametre")
        shutil.copy("tars.py", "tars.py.vue2"); open("tars.py", "w").write(t)
    print("voir_traj.py et tars.py patches, sauvegardes en .vue2")


if __name__ == "__main__":
    main()

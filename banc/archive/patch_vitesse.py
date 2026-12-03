#!/usr/bin/env python3
"""Sequence complete depuis les bras le long du corps, a vitesse reelle.

    python3 patch_vitesse.py

Deux manques.

1. Le rejeu demarrait deja en T-pose : le segment bras le long du corps vers
   la T-pose n'existait pas. Le bras apparaissait donc ecarte, ce qui se voit
   comme une teleportation. La sequence complete est maintenant :

       repos (keyframe, bras le long du corps)
         -> T-pose            interpolation articulaire hardcodee
         -> ciel              au-dessus du plateau
         -> au-dessus de la case
         -> depart de la trajectoire
         -> descente, fermeture, levee

2. La vitesse etait reglee en pas de simulation, donc elle dependait du
   nombre de poses de chaque phase. Elle est maintenant en DEGRES PAR
   SECONDE d'articulation, comme un vrai bras : la duree de chaque segment
   se calcule depuis l'angle reellement parcouru.

       --vitesse 45     45 deg/s, defaut, lisible a l'oeil
       --vitesse 90     allure proche d'un G1 en mouvement franc
       --vitesse 15     au ralenti pour examiner un detail

Sauvegarde en .vitesse.
"""
import re, shutil, sys

JOUER = '''def _repos_keyframe(side):
    """Pose du bras dans la keyframe : bras le long du corps."""
    return {T.ACT[j]: float(T.M.key_qpos[0][T.M.jnt_qposadr[j]])
            for j in T.BRAS[side]}


def jouer(v, pl, lent, pose=None, depuis_repos=False, case=None):
    """Rejoue la sequence complete, pince animee, a vitesse d'articulation
    constante. Sans physique : on regarde la geometrie et le geste. La prise
    reelle, avec contacts et levee mesuree, c'est prendre.py qui la fait.
    """
    side, po = pl["side"], pl["poses"]
    ip = pl.get("i_prise", 2 + int(pl["ns"]))
    JDE = {T.ACT[j]: j for j in T.BRAS[side]}
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)

    h = T.MAINS[side]
    x_pre = 0.0
    if pl.get("diam"):
        r = h.serrer_a(min(0.094, pl["diam"] + 0.012))[0]
        x_pre = 0.0 if r is None else r
    doigts = lambda x: {T.M.jnt_qposadr[T.M.actuator_trnid[a, 0]]: q
                        for a, q in h.consignes(x).items()}

    if pose is not None:
        for a, x in po[min(pose, len(po) - 1)].items():
            T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = x
        for adr, q in doigts(x_pre).items():
            T.D.qpos[adr] = q
        mujoco.mj_forward(T.M, T.D)
        if v is not None:
            v.sync()
        return

    vit = 45.0
    if "--vitesse" in sys.argv:
        vit = float(sys.argv[sys.argv.index("--vitesse") + 1])
    if lent:
        vit /= 2.0
    pause = "--pause" in sys.argv
    HZ = 60.0

    amont = [] if case is None else T.approche(side, case, po[0])[0]
    depart = _repos_keyframe(side)
    for a, x in depart.items():
        T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = x
    for adr, q in doigts(x_pre).items():
        T.D.qpos[adr] = q
    mujoco.mj_forward(T.M, T.D)
    if v is not None:
        v.sync()
        time.sleep(1.5)          # on voit la posture de depart avant que ca bouge

    def phase(nom, suite, fermeture=None, mini=0.0):
        """mini : duree plancher en secondes. La descente et la fermeture ne
        font presque pas tourner les articulations, donc la regle en degres
        par seconde les expedierait en trois dixiemes de seconde alors que
        ce sont justement les phases a examiner."""
        if not suite:
            return
        tot = 0.0
        prec0 = {a: float(T.D.qpos[T.M.jnt_qposadr[JDE[a]]]) for a in JDE}
        p = dict(prec0)
        for c in suite:
            tot += max(abs(c[a] - p[a]) for a in c); p = dict(c)
        duree = max(np.degrees(tot) / vit, mini)
        etire = duree / max(np.degrees(tot) / vit, 1e-6)
        print(f"    >> {nom} : {np.degrees(tot):.0f} deg en {duree:.1f} s")
        if pause:
            input("       entree...")
        prec = prec0
        for i, cible in enumerate(suite):
            dq = max(abs(cible[a] - prec[a]) for a in cible)
            n = max(2, int(np.degrees(dq) / vit * HZ * etire),
                    int(mini * HZ / max(1, len(suite))))
            for s in range(1, n + 1):
                for a, x in cible.items():
                    T.D.qpos[T.M.jnt_qposadr[JDE[a]]] = prec[a] + (x - prec[a]) * s / n
                if fermeture is not None:
                    t = (i + s / n) / max(1, len(suite))
                    for adr, q in doigts(fermeture[0] + (fermeture[1]
                                         - fermeture[0]) * t).items():
                        T.D.qpos[adr] = q
                mujoco.mj_forward(T.M, T.D)
                if v is not None:
                    v.sync(); time.sleep(1.0 / HZ)
            prec = dict(cible)

    phase("bras le long du corps -> T-pose", [T.c_ouverte(side)])
    phase(f"T-pose -> au-dessus de la case ({len(amont)} poses)", amont)
    phase("transit", po[:1])
    phase("descente dans la case", po[1:ip], mini=4.0)
    phase("FERMETURE de la pince", [po[ip]] * 2, fermeture=(x_pre, pl["ff"]), mini=2.5)
    phase("levee", po[ip + 1:], mini=3.0)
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
    if "_repos_keyframe" in v:
        sys.exit("ARRET : voir_traj.py deja patche. Rien ecrit.")
    if "def _doigts(" not in v:
        sys.exit("ARRET : lancer patch_vue2.py avant. Rien ecrit.")
    v = un(r'def _doigts\(side, x\):.*?\n    print\("    >> fin"\)\n', JOUER, v,
           "voir_traj.py : sequence complete, vitesse en degres par seconde")
    shutil.copy("voir_traj.py", "voir_traj.py.vitesse"); open("voir_traj.py", "w").write(v)
    print("voir_traj.py patche, sauvegarde en .vitesse")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Voir une trajectoire de saisie, point de passage par point de passage.

    python3 voir_traj.py              les 9 cases a la suite
    python3 voir_traj.py 5            une seule case
    python3 voir_traj.py 5 --lent     au ralenti
    python3 voir_traj.py 5 --pose 25  fige le bras sur le point 25 et attend
    python3 voir_traj.py --muet       sans viewer, juste la table
    python3 voir_traj.py 5 --physique physique reelle, marqueurs de visee
    python3 voir_traj.py 5 --physique --libre   descente, fermeture et levee
                                               d'un trait, sans arret

Marqueurs dans la vue :
    vert   point de passage atteint a moins de 5 mm
    orange entre 5 et 10 mm
    rouge  rate, au-dela de 10 mm
    bleu   point de prise
La table imprimee donne, pour chaque point, sa hauteur et l'erreur de l'IK.
"""
import sys, time
import numpy as np
import mujoco
import mujoco.viewer
from dataclasses import asdict
import config as C
import ik
import tars as T
import prendre as P
import pilote_corps

VERT, ORANGE, ROUGE, BLEU = ((0.2, .85, .3, 1), (1, .65, 0, 1),
                             (.9, .15, .15, 1), (.2, .5, 1, 1))
MAGENTA, CYAN = (1, .2, .9, 1), (0, 1, 1, 1)


def couleur(e, i, i_prise):
    if i == i_prise:
        return BLEU
    return VERT if e < 0.005 else (ORANGE if e < 0.010 else ROUGE)


def marqueurs(v, pl):
    """Une sphere par point de passage, coloree par la qualite de l'IK."""
    n = len(pl["etapes"])
    i_prise = 2 + int(pl["ns"])
    v.user_scn.ngeom = 0
    for i, (p, d) in enumerate(zip(pl["etapes"], pl["diag"])):
        if v.user_scn.ngeom >= v.user_scn.maxgeom:
            break
        g = v.user_scn.geoms[v.user_scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.006, 0, 0]), np.asarray(p, float),
                            np.eye(3).flatten(), np.array(couleur(d["ep"], i, i_prise),
                                                          dtype=np.float32))
        v.user_scn.ngeom += 1


def table(nom, pl):
    i_prise = 2 + int(pl["ns"])
    print(f"\n{nom} : bras {pl['side']}, {len(pl['etapes'])} points, "
          f"erreur maxi {pl['err']*1000:.1f} mm, orientation {np.degrees(pl['erro']):.1f} deg")
    print(f"  {'#':>3}  {'role':14}{'x':>8}{'y':>8}{'z':>8}{'err_mm':>9}"
          f"{'coll_mm':>9}  etat")
    ncol = 0
    for i, (p, d) in enumerate(zip(pl["etapes"], pl["diag"])):
        role = ("transit" if i == 0 else "pre-descente" if i == 1 else
                "prise" if i == i_prise else
                "descente" if i < i_prise else "levee")
        c = float(d.get("coll", 0.0)) * 1000.0
        ncol += c > 0
        m = "ok" if d["ep"] < 0.005 else ("limite" if d["ep"] < 0.010 else "RATE")
        if c > 0:
            m = "DANS LE CORPS"
        print(f"  {i:>3}  {role:14}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
              f"{d['ep']*1000:9.1f}{c:9.1f}  {m}")
    if ncol:
        print(f"  --> {ncol} points traversent encore le corps du robot")


def _repos_keyframe(side):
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


def _bille(v, p, coul, r=0.006):
    """Une sphere de plus dans la scene utilisateur du viewer."""
    if v is None or v.user_scn.ngeom >= v.user_scn.maxgeom:
        return
    g = v.user_scn.geoms[v.user_scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([r, 0, 0]), np.asarray(p, float),
                        np.eye(3).flatten(), np.array(coul, dtype=np.float32))
    v.user_scn.ngeom += 1


def entrefer(side):
    """(milieu reel de l'entrefer en repere monde, ecartement des mors).

    Mesure sur les meshes de collision par mj_geomDistance, qui rend les deux
    points les plus proches des deux mors. Ne jamais prendre la moyenne des
    origines des deux geoms : les deux mors sont deux meshes differents.
    """
    g1, g2 = T.MAINS[side].bouts
    ft = np.zeros(6)
    e = mujoco.mj_geomDistance(T.M, T.D, g1, g2, 0.3, ft)
    return (ft[:3] + ft[3:]) / 2.0, float(e)


def rapport(nom, side, cible, mil, ecart):
    """Ecart decompose dans le repere de la pince.

    Le site {cote}_tcp n'a pas de rotation propre dans wrist_yaw_link : sa
    colonne y est la direction d'ouverture des mors, sa colonne x leur
    profondeur. Un ecart de 10 mm le long des mors fait rater la prise, le
    meme ecart en profondeur ne se voit pas : les mors font 66 mm de long.
    """
    s = T.sid(f"{side}_tcp")
    R = T.D.site_xmat[s].reshape(3, 3)
    tcp = T.D.site_xpos[s].copy()
    print(f"\n  {nom} : instant de fermeture, bras {side}")
    print(f"  {'ecart':18}{'mors':>9}{'prof':>9}{'vert':>9}{'norme':>9}  (mm)")
    for lbl, p in (("tcp - vise", tcp - cible), ("entrefer - vise", mil - cible),
                   ("entrefer - tcp", mil - tcp)):
        print(f"  {lbl:18}{R[:, 1] @ p * 1000:9.1f}{R[:, 0] @ p * 1000:9.1f}"
              f"{p[2] * 1000:9.1f}{np.linalg.norm(p) * 1000:9.1f}")
    print(f"  ecartement des mors {ecart * 1000:.1f} mm")
    print("  cyan sur bleu et magenta a cote  -> le TCP n'est pas le centre "
          "de serrage")
    print("  cyan deja a cote du bleu         -> la physique n'atteint pas "
          "la consigne")
    contacts_bras(side)


def contacts_bras(side):
    """Contacts entre un corps du bras ou de la pince et tout le reste."""
    m, d = T.M, T.D
    nb = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "?"
    ng = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    vus = []
    for c in d.contact[:d.ncon]:
        b1, b2 = nb(m.geom_bodyid[c.geom1]), nb(m.geom_bodyid[c.geom2])
        a1, a2 = any(k in b1 for k in cle), any(k in b2 for k in cle)
        if a1 == a2:
            continue
        g_bras, g_autre = (c.geom1, c.geom2) if a1 else (c.geom2, c.geom1)
        vus.append((nb(m.geom_bodyid[g_bras]), ng(g_bras),
                    nb(m.geom_bodyid[g_autre]), ng(g_autre), -c.dist * 1000))
    if not vus:
        print("  contacts du bras : aucun")
        return
    print("  contacts du bras :")
    for bb, gb, ba, ga, p in sorted(vus, key=lambda x: -x[4]):
        print(f"    {bb:28} {gb:30} -> {ba:16} {ga:22} {p:6.1f} mm")


def jouer_physique(pl, cible, nom, stop=True):
    """Rejoue la saisie avec la physique et montre ou la pince ferme vraiment.

    Passe par tars.executer inchange, avec son propre pilote de corps : meme
    rampe, memes durees, meme physique que prendre.py. Seul ajout, un crochet
    sur `pas` qui redessine les trois marqueurs et fige la vue au premier pas
    ou la consigne de pince quitte sa valeur de pre-ouverture.
    """
    side = pl["side"]
    h = T.MAINS[side]
    c = pilote_corps.corps(T.M, T.D, vue=True)
    x_pre = h.serrer_a(min(0.094, pl.get("ouv_pre")
                             or pl.get("diam", 0.03) + 0.012))[0]
    q_pre = h.q_de(0.0 if x_pre is None else x_pre)
    a0 = h.act[0]
    fige, cpt = [], [0]
    saut = 12
    if "--saut" in sys.argv:
        saut = max(1, int(sys.argv[sys.argv.index("--saut") + 1]))
    # --lent : temps reel. --ralenti N : N fois plus lent que le temps reel.
    # Dans les deux cas chaque pas est dessine, sinon on ne voit rien.
    ralenti = 1.0 if "--lent" in sys.argv else 0.0
    if "--ralenti" in sys.argv:
        try:
            ralenti = float(sys.argv[sys.argv.index("--ralenti") + 1])
        except (IndexError, ValueError):
            ralenti = 1.0
    if ralenti:
        saut = 1
    pas0 = c.pas

    def pas(k=1):
        """Avance la physique et ne dessine qu'un pas sur `saut`, jusqu'a ce
        que la pince commence a se fermer. mj_step est appele directement :
        la simulation est identique, c'est le rendu et le sommeil de
        CorpsMujoco.pas qui sautent."""
        for _ in range(k):
            mujoco.mj_step(T.M, T.D)
            cpt[0] += 1
            serre = abs(float(T.D.ctrl[a0]) - q_pre) > 1e-6
            if c.v is None:
                continue
            if not serre and not fige and cpt[0] % saut:
                continue
            c.v.user_scn.ngeom = 0
            _bille(c.v, cible, BLEU, 0.008)
            _bille(c.v, T.D.site_xpos[T.sid(f"{side}_tcp")], CYAN)
            mil, ecart = entrefer(side)
            _bille(c.v, mil, MAGENTA)
            c.v.sync()
            if ralenti:
                time.sleep(T.M.opt.timestep * ralenti)
            elif serre or fige:
                time.sleep(0.002)
            if not fige and serre:
                fige.append(1)
                rapport(nom, side, cible, mil, ecart)
                if stop:
                    input("  entree pour laisser la pince se fermer...")

    c.pas = pas
    try:
        r = T.executer(pl, objet=nom, corps=c)
    finally:
        c.pas = pas0
    _m, ecart = entrefer(side)
    print(f"  apres fermeture : entrefer {ecart * 1000:.1f} mm, "
          f"contact {r['contact']}, pts {r['pts']}")
    if "levee" in r:
        print(f"  levee {r['levee'] * 1000:.1f} mm, "
              f"inclinaison {r['incl']:.1f} deg")
    # Toujours, meme avec --libre : celui-ci ne coupe que l'arret a la
    # fermeture, sinon la fenetre se refermerait sur la fin de la levee.
    input("  entree pour fermer la vue...")
    c.liberer()
    c.fermer()
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    lent = "--lent" in sys.argv
    muet = "--muet" in sys.argv
    phys = "--physique" in sys.argv
    pose = None
    if "--pose" in sys.argv:
        pose = int(sys.argv[sys.argv.index("--pose") + 1])
    cases = [int(args[0])] if args else sorted(C.CASES)
    v = None if (muet or phys) else mujoco.viewer.launch_passive(T.M, T.D)
    try:
        for k in cases:
            nom = C.CASES[k]["nom"]
            pr = P.PRISES[nom]
            pos = P.pose_case(k, pr)
            pl = T.plan_prise(pos, asdict(pr), case=k)
            if not pl["ok"]:
                print(f"\n{nom} : {pl['etat']}")
                continue
            table(nom, pl)
            if phys:
                pl["case"] = k
                jouer_physique(pl, pos + np.array([0.0, 0.0, pr.dzg]), nom,
                               stop="--libre" not in sys.argv)
                continue
            if v is not None:
                try:
                    marqueurs(v, pl)
                except Exception as e:      # l'API des marqueurs varie selon
                    print(f"  (marqueurs indisponibles : {e})")  # la version
                jouer(v, pl, lent, pose, False, k)
                if pose is not None:
                    try:
                        t = ik.corps_touches(T.M, T.D, pl["side"])
                        print(f"  corps traverses a ce point : {', '.join(t) or 'aucun'}")
                    except Exception as e:
                        print(f"  (diagnostic de collision indisponible : {e})")
                if pose is not None or len(cases) == 1:
                    input("  entree pour continuer...")
                else:
                    time.sleep(1.0)
    finally:
        if v is not None and pose is None and len(cases) > 1:
            input("\nentree pour fermer...")
        if v is not None:
            v.close()


if __name__ == "__main__":
    main()

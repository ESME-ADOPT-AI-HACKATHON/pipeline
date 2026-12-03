#!/usr/bin/env python3
"""Greffe un mode --physique dans voir_traj.py.

    python3 patch_visee.py

voir_traj.py rejoue en mj_forward sur qpos : il montre le plan, jamais ce que
la physique en fait. Le defaut de visee a la fermeture est entre les deux, donc
invisible dans ce mode. Le mode ajoute rejoue la VRAIE physique, par
tars.executer inchange, avec un pilote de corps instrumente, et pose trois
marqueurs :

    bleu     point de prise planifie, la cible de l'IK
    cyan     site {cote}_tcp, la ou l'IK croit amener la pince
    magenta  milieu reel de l'entrefer des deux mors, mesure par
             mj_geomDistance sur les meshes de collision

Le milieu de l'entrefer n'est PAS la moyenne des origines des deux geoms :
Dex1_finger_link_1 et Dex1_finger_link_2 sont deux meshes differents, leurs
origines ne disent rien du plan de serrage. mj_geomDistance rend les deux
points les plus proches des deux meshes, leur milieu est le centre de serrage.

Sauvegarde dans voir_traj.py.avant_visee. Refuse d'ecrire si le fichier ne
contient pas exactement les ancrages attendus.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "voir_traj.py"

AIDE = '    python3 voir_traj.py --muet       sans viewer, juste la table'
AIDE_N = AIDE + """
    python3 voir_traj.py 5 --physique physique reelle, marqueurs de visee
    python3 voir_traj.py 5 --physique --libre   sans arret a la fermeture"""

IMP = 'import prendre as P'
IMP_N = 'import prendre as P\nimport pilote_corps'

COUL = """VERT, ORANGE, ROUGE, BLEU = ((0.2, .85, .3, 1), (1, .65, 0, 1),
                             (.9, .15, .15, 1), (.2, .5, 1, 1))"""
COUL_N = COUL + """
MAGENTA, CYAN = (1, .2, .9, 1), (0, 1, 1, 1)"""

BLOC = '''def _bille(v, p, coul, r=0.006):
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
    print(f"\\n  {nom} : instant de fermeture, bras {side}")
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
    x_pre = h.serrer_a(min(0.094, pl.get("diam", 0.03) + 0.012))[0]
    q_pre = h.q_de(0.0 if x_pre is None else x_pre)
    a0 = h.act[0]
    fige = []
    pas0 = c.pas

    def pas(k=1):
        pas0(k)
        if c.v is None:
            return
        c.v.user_scn.ngeom = 0
        _bille(c.v, cible, BLEU, 0.008)
        _bille(c.v, T.D.site_xpos[T.sid(f"{side}_tcp")], CYAN)
        mil, ecart = entrefer(side)
        _bille(c.v, mil, MAGENTA)
        c.v.sync()
        if not fige and abs(float(T.D.ctrl[a0]) - q_pre) > 1e-6:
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
    if stop:
        input("  entree pour fermer la vue...")
    c.liberer()
    c.fermer()
    return r


def main():'''

M1 = '    muet = "--muet" in sys.argv'
M1_N = M1 + '\n    phys = "--physique" in sys.argv'

M2 = '    v = None if muet else mujoco.viewer.launch_passive(T.M, T.D)'
M2_N = '    v = None if (muet or phys) else mujoco.viewer.launch_passive(T.M, T.D)'

M3 = '            table(nom, pl)'
M3_N = '''            table(nom, pl)
            if phys:
                pl["case"] = k
                jouer_physique(pl, pos + np.array([0.0, 0.0, pr.dzg]), nom,
                               stop="--libre" not in sys.argv)
                continue'''

REMPL = [(AIDE, AIDE_N), (IMP, IMP_N), (COUL, COUL_N), ("def main():", BLOC),
         (M1, M1_N), (M2, M2_N), (M3, M3_N)]


def main():
    if not F.exists():
        sys.exit(f"{F} introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "jouer_physique" in s:
        sys.exit("deja greffe, rien a faire")
    for vieux, _ in REMPL:
        n = s.count(vieux)
        if n != 1:
            sys.exit(f"ancrage trouve {n} fois au lieu d'une :\n{vieux[:70]}")
    for vieux, neuf in REMPL:
        s = s.replace(vieux, neuf, 1)
    (ICI / "voir_traj.py.avant_visee").write_text(F.read_text())
    F.write_text(s)
    print("voir_traj.py greffe, sauvegarde dans voir_traj.py.avant_visee")
    print("essayer :  python3 voir_traj.py 5 --physique")


if __name__ == "__main__":
    main()

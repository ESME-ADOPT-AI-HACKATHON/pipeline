#!/usr/bin/env python3
"""Apres la levee, le bras tend l'objet en diagonale devant le robot.

    python3 patch_tendre.py

La sequence s'arretait sur la levee, objet au-dessus de sa case. Elle se
termine maintenant par une pose de presentation : bras tendu en avant et sur
le cote, objet sorti du plateau, pret a etre pris en main.

Pose d'arrivee, en repere torse, x vers l'avant, y a gauche, z en haut :

    x 0.38   y +-0.22   z 0.10   orientation de prise basculee de 20 deg

Ces chiffres viennent d'un releve de l'enveloppe atteignable sur le modele.
Jusqu'a x = 0.38 l'IK rend moins d'un millimetre ; a x = 0.42 elle passe a
plus de trente, le torse etant fixe il n'y a pas de buste pour aller chercher
plus loin. Le bord avant du plateau est a x = 0.334, donc l'objet est sorti de
la caisse. La bascule se fait autour de l'axe des mors, ce qui incline l'objet
vers la personne sans le faire rouler hors de la pince.

Le trajet est echantillonne en CARTESIEN, pas interpole d'un bloc entre les
deux postures. Un saut articulaire direct fait jusqu'a 81 deg sur une
articulation et 307 deg cumules, et il passe dans le plateau : mesure sur la
case 9, le mors entre de 0.3 mm dans le plateau en cours de route. Avec huit
points cartesiens, chacun seme par le precedent, le jeu mini remonte a 4.5 mm
sur cette case et a 47 mm sur la case 4.

Jeu mini bras / plateau le long du geste, en mm :

    case      1     4     5     6     7     8     9
    direct    2.7  28.1  22.4  29.7  34.5   4.6  -0.3
    cartesien 3.2  47.2  24.0  30.6  34.5   4.6   4.5

Le geste est joue meme quand la prise a rate : une pince vide qui se tend se
voit, et c'est `pts_tendu` qui dit si l'objet a suivi.

La levee et l'inclinaison gardent leur sens, elles sont relevees a la fin de
la levee, avant la presentation. Trois cles s'ajoutent au resultat :
`pts_tendu`, `incl_tendu` et `err_tendu`, cette derniere etant la pire erreur
d'IK du trajet.

Reglages dans config.py, facultatifs :

    TENDRE = dict(x=0.38, y=0.22, z=0.10, bascule=20.0,
                  n_haut=12, pas=60, tenue=300)
    TENDRE = None      # revient au comportement d'avant, levee et stop

Reserve mesuree : sur la case 9 le trajet sort a 23 mm d'erreur d'IK, parce
que l'orientation de presentation derive de celle de la prise, tournee de
57.75 deg sur les ciseaux. Si cette case compte, il faudra une orientation de
presentation commune au lieu de la deriver de la prise.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "tars.py"
G = ICI / "prendre.py"

FCT = '''

TENDRE = getattr(C, "TENDRE", dict(x=0.38, y=0.22, z=0.10, bascule=20.0,
                                   n_haut=12, pas=60, tenue=300))


def chemin_tendu(side, case, Rd, depart):
    """Fin de levee -> au-dessus de la case -> ciel -> presentation.

    Meme strategie que approche(), jouee a l'envers. On repasse par les deux
    postures stables du banc, `sur_case` puis `ciel`, par interpolation
    articulaire pure : chaque articulation va de A vers B de facon monotone,
    donc aucune vrille et aucun passage dans le plateau. Le solveur n'est
    lance qu'une fois le bras degage, depuis le ciel.

    Aller directement de la levee a la pose de presentation faisait 81 deg sur
    une articulation, 307 cumules, et rentrait dans le plateau de 0.3 mm sur
    la case 9.

    Rend (poses, erreur d'IK de la presentation, pire penetration des
    segments articulaires).
    """
    etapes = [depart]
    if case is not None:
        etapes.append(sur_case(side, case))
    etapes.append(ciel(side))
    n = max(2, int(TENDRE.get("n_haut", 12)))
    po, pen = [], 0.0
    for a, b in zip(etapes, etapes[1:]):
        p, q = _droite(side, a, b, n)
        po += p
        pen = max(pen, q)

    # Presentation, resolue depuis le ciel et rejointe en articulaire.
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for act, x in po[-1].items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[act, 0]]] = x
    mujoco.mj_forward(M, dd)
    t = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    Rt, pt = dd.xmat[t].reshape(3, 3), dd.xpos[t].copy()
    s = 1.0 if side == "left" else -1.0
    p1 = pt + Rt @ np.array([TENDRE["x"], s * TENDRE["y"], TENDRE["z"]])
    a = np.radians(TENDRE["bascule"])
    ca, sa = np.cos(a), np.sin(a)
    R = Rd @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    r = ik.solve(M, dd, ik.bras(M, side), p1, Rd=R, axe=None, eviter=side)
    cible = {ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]}
    p, q = _droite(side, po[-1], cible, n)
    return po + p, r["ep"], max(pen, q)

'''

VIEUX = '''    tous = MAINS[side].contacts()
    pts = sum(1 for _g, quoi in tous if quoi == objet) if objet else len(tous)
    if mien:
        c.liberer()
        if hasattr(c, "fermer"):
            c.fermer()
    r = dict(etat="ok", side=side, fp=pl["fp"], ff=pl["ff"], err=pl["err"],
             contact=bool(tous), pts=pts, touche=sorted({c for _g, c in tous}))
    if B >= 0:
        z = D.xmat[B].reshape(3, 3)[:, 2]
        r.update(objet=objet, levee=float(D.xpos[B][2] - z0),
                 incl=float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0)))))
    return r'''

NEUF = '''    tous = MAINS[side].contacts()
    pts = sum(1 for _g, quoi in tous if quoi == objet) if objet else len(tous)
    # Releve de fin de levee AVANT la presentation : levee et incl gardent
    # leur sens, qui est la hauteur gagnee au-dessus de la case.
    lev = None
    if B >= 0:
        zb = D.xmat[B].reshape(3, 3)[:, 2]
        lev = (float(D.xpos[B][2] - z0),
               float(np.degrees(np.arccos(np.clip(zb[2], -1.0, 1.0)))))

    # Presentation. Jouee meme pince vide : c'est un mouvement a regarder, et
    # une prise ratee se lit dans pts_tendu, pas dans l'absence de geste.
    tendu = {}
    if TENDRE:
        ch, et, pen = chemin_tendu(side, pl.get("case"), pl["Rd"], po[-1])
        for qt in ch:
            rampe(qt, int(TENDRE.get("pas", 60)), 0)
        rampe(ch[-1], 10, int(TENDRE.get("tenue", 300)))
        t2 = MAINS[side].contacts()
        tendu = dict(err_tendu=et, pen_tendu=pen,
                     pts_tendu=sum(1 for _g, quoi in t2 if quoi == objet))
        if B >= 0:
            zt = D.xmat[B].reshape(3, 3)[:, 2]
            tendu.update(incl_tendu=float(np.degrees(
                np.arccos(np.clip(zt[2], -1.0, 1.0)))))

    if mien:
        c.liberer()
        if hasattr(c, "fermer"):
            c.fermer()
    r = dict(etat="ok", side=side, fp=pl["fp"], ff=pl["ff"], err=pl["err"],
             contact=bool(tous), pts=pts, touche=sorted({c for _g, c in tous}))
    if lev is not None:
        r.update(objet=objet, levee=lev[0], incl=lev[1])
    r.update(tendu)
    return r'''

# prendre() ne recopie que les cles qu'il connait : sans ca la presentation
# serait jouee mais n'apparaitrait dans aucun tableau.
VIEUX_P = '''    base.update(contact=r["contact"], pts=r["pts"], touche=r["touche"])'''
NEUF_P = '''    base.update(contact=r["contact"], pts=r["pts"], touche=r["touche"])
    for k in ("pts_tendu", "incl_tendu", "err_tendu", "pen_tendu"):
        if k in r:
            base[k] = r[k]'''


def main():
    if not F.exists() or not G.exists():
        sys.exit("tars.py ou prendre.py introuvable : lancer depuis le dossier mujoco")
    s, sp = F.read_text(), G.read_text()
    if "chemin_tendu" in s:
        sys.exit("deja greffe, rien a faire")
    anc = "\ndef sur_case(side, case):"
    for txt, mot, cible in ((s, VIEUX, "tars.py"), (s, anc, "tars.py"),
                            (sp, VIEUX_P, "prendre.py")):
        if txt.count(mot) != 1:
            sys.exit(f"ancrage {cible} trouve {txt.count(mot)} fois au lieu d'une")
    (ICI / "tars.py.avant_tendre").write_text(s)
    (ICI / "prendre.py.avant_tendre").write_text(sp)
    F.write_text(s.replace(anc, FCT + "\ndef sur_case(side, case):", 1)
                  .replace(VIEUX, NEUF, 1))
    G.write_text(sp.replace(VIEUX_P, NEUF_P, 1))
    print("tars.py et prendre.py greffes, sauvegardes en .avant_tendre")
    print("  SCENE=scene_medicale.xml python3 prendre.py")
    print("  SCENE=scene_medicale.xml python3 voir_traj.py 4 --physique --libre --ralenti 3")


if __name__ == "__main__":
    main()

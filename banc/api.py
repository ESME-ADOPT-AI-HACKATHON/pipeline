#!/usr/bin/env python3
"""Point d'entree unique du banc, pour le pipeline voix et vision.

    import os
    os.environ["SCENE"] = "scene_medicale.xml"   # AVANT le premier import
    import api

    r = api.saisir({"nom": "rouleau", "case": 8,
                    "xyz": [0.016, 0.184, 0.554], "angle": 0.0})
    if r["tenu"]:
        ...

Un seul appel fait tout : approche, descente, fermeture, levee, puis le bras
tend l'objet devant le robot. Rien n'est imprime, tout est dans le dictionnaire
rendu. Aucune exception n'est levee pour un echec de saisie, c'est `etat` qui
le dit ; les exceptions sont reservees aux erreurs de programmation, reference
inconnue ou scene mal montee.

Le contrat d'entree est celui de vision.py :

    nom     la reference, telle qu'ecrite dans fiches_objets.json
    case    le numero de compartiment, 1 a 9
    xyz     le CENTRE de l'objet dans le repere camera, en metres
    angle   le lacet de l'objet dans le repere plateau, en degres

Le point de prise, la largeur de prise et le serrage ne viennent pas de la
vision : ce sont des proprietes de la reference et ils sortent de la fiche.

Contraintes heritees du banc, a connaitre avant de brancher quoi que ce soit :

  - la scene est chargee a l'import de `tars`, donc la variable
    d'environnement SCENE doit etre posee avant le premier import et ne peut
    plus changer ensuite dans le meme processus ;
  - l'etat MuJoCo est global et partage. Un seul robot par processus, et
    aucune lecture concurrente de la scene pendant un `saisir`, sinon on lit
    des poses de milieu de trajectoire ;
  - `saisir` est bloquant et dure quelques secondes.
"""
import numpy as _np
import mujoco as _mj

import vision as _v
import prendre as _p
import tars as _t
import ik as _ik
import pilote_corps as _pc
import config as _c

# Tous les etats possibles de `saisir`, du plus precoce au plus tardif.
ETATS = {
    "case_inconnue": "le numero de case n'est pas dans config.CASES",
    "hors_plage_main": "aucun bras ne peut planifier cette prise",
    "ik_inatteignable": "la pose de prise est hors de portee",
    "pas_de_contact": "la pince s'est fermee sans rien toucher",
    "objet_absent": "aucun corps de ce nom dans la scene, "
                    "config.CASES et la scene generee se contredisent",
    "objet_perdu": "touche puis perdu, ou leve moins que le seuil",
    "ok": "objet saisi et leve au-dessus du seuil",
}

REUSSIS = ("ok",)


def references():
    """Les references que le banc sait saisir, avec leur case par defaut."""
    return {n: d["case"] for n, d in _v.NOMINAL.items()}


def cases():
    """La table case -> nom d'objet telle que le banc la connait aujourd'hui.
    C'est cette table que la vision est censee remplacer a terme : elle est
    figee dans config.CASES et lue a l'import."""
    return {k: d["nom"] for k, d in sorted(_c.CASES.items())}


def saisir(detection, vue=False, z_vision=False):
    """Saisit l'objet d'une detection et le tend devant le robot.

    Rend un dictionnaire :

        etat        une des cles d'ETATS
        tenu        True si l'objet est encore dans la pince a la fin du
                    geste de presentation. C'est le seul booleen qui dit si
                    la personne peut prendre l'objet.
        case, objet, bras
        err_mm      erreur d'IK a la pose de prise
        levee_mm    hauteur gagnee par l'objet au-dessus de sa case
        pts         contacts pince/objet apres la levee
        pts_tendu   contacts pince/objet apres la presentation
        incl_tendu  inclinaison de l'objet a la fin, en degres

    Leve KeyError si la reference est inconnue, avec la liste des connues.
    """
    if int(detection.get("case", -1)) == case_perfusion():
        return porter(vue=vue)
    r = _v.prendre_vu(detection, vue=vue, objet=detection["nom"],
                      z_vision=z_vision)
    return _normalise(r, detection["nom"], detection.get("case"))


def saisir_case(case, vue=False):
    """Variante sans vision : saisit ce que config.CASES dit etre dans la
    case, a sa position nominale. Sert aux essais et aux demos quand la
    vision n'est pas branchee."""
    if int(case) == case_perfusion():
        return porter(vue=vue)
    nom = _c.CASES[case]["nom"]
    return _normalise(_p.prendre(case, _p.PRISES[nom], vue=vue, objet=nom),
                      nom, case)


def _normalise(r, nom, case):
    """Memes cles quel que soit l'etat, pour que l'appelant n'ait pas a
    tester la presence de chacune. `side` devient `bras`."""
    out = dict(etat=r.get("etat", "inconnu"), objet=nom,
               case=r.get("case", case), bras=r.get("side"),
               tenu=bool(r.get("pts_tendu", 0)),
               pts=r.get("pts", 0), pts_tendu=r.get("pts_tendu", 0))
    for k in ("err_mm", "levee_mm", "incl", "incl_tendu", "err_tendu",
              "touche", "detail"):
        out[k] = r.get(k)
    return out


# ---------------------------------------------------------------------------
# Case virtuelle 10 : porter, pas saisir
# ---------------------------------------------------------------------------

_PORTER = dict(case=10, bras="right", x=0.44, y=0.22, z=0.25, plongee=0.0,
               ouverture=0.0, n_haut=14, pas=70, tenue=600)


def _cfg_porter():
    return dict(_PORTER, **getattr(_c, "PORTER", {}))


def case_perfusion():
    """Numero de la case virtuelle. Elle n'est pas dans config.CASES, elle ne
    contient aucun objet et n'apparait ni dans marges.py ni dans la campagne :
    il n'y a rien a y mesurer."""
    return int(_cfg_porter()["case"])


def porter(bras=None, vue=False, ouverture=None):
    """Leve le bras devant le robot, main en hauteur, sans passer par le
    plateau. Sert a presenter la main pour y accrocher une poche de perfusion.

    Le chemin reprend la chaine d'approche : repos -> ciel -> pose haute, en
    interpolation articulaire pure, donc chaque articulation va de A vers B de
    facon monotone. Le solveur ne resout que la pose finale, et elle est hors
    du volume du plateau.

    Rend un dictionnaire de la meme forme que `saisir`, avec `etat` a `ok`
    quand la pose est atteinte a moins de 5 mm, `ik_inatteignable` sinon.
    `tenu` est toujours False : il n'y a rien a tenir.
    """
    cf = _cfg_porter()
    side = bras or cf["bras"]
    ouv = cf["ouverture"] if ouverture is None else ouverture
    m, D = _t.M, _t.D

    dd = _mj.MjData(m)
    _mj.mj_resetDataKeyframe(m, dd, 0)
    _mj.mj_forward(m, dd)
    b = _mj.mj_name2id(m, _mj.mjtObj.mjOBJ_BODY, "torso_link")
    Rt, pt = dd.xmat[b].reshape(3, 3), dd.xpos[b].copy()
    s = 1.0 if side == "left" else -1.0
    p = pt + Rt @ _np.array([cf["x"], s * cf["y"], cf["z"]])
    # Seul l'axe des doigts est contraint, le roulis autour de lui reste
    # libre. Imposer l'orientation complete coute toute la portee : le bras
    # pliait le coude a -52 deg et la main restait a 307 mm de l'epaule pour
    # une portee de 531. Avec la contrainte partielle il se tend, coude a
    # -2 deg et main a 452 mm, en gardant l'IK sous le millimetre.
    a = _np.radians(cf.get("plongee", 0.0))
    u = Rt @ _np.array([_np.cos(a), 0.0, -_np.sin(a)])

    # Le solveur part quand meme de `ciel` comme graine : c'est une posture
    # bras leve, donc proche de la solution cherchee, et ca ne dit rien du
    # chemin qui sera joue.
    depart = _t.ciel(side)
    for act, x in depart.items():
        dd.qpos[m.jnt_qposadr[m.actuator_trnid[act, 0]]] = x
    _mj.mj_forward(m, dd)
    r = _ik.solve(m, dd, _ik.bras(m, side), p,
                  axe=(_ik.AX_DOIGTS, u), eviter=side)
    cible = {_t.ACT[j]: float(dd.qpos[m.jnt_qposadr[j]]) for j in _t.BRAS[side]}

    out = dict(etat="ok", objet=None, case=int(cf["case"]), bras=side,
               tenu=False, pts=0, pts_tendu=0, err_mm=r["ep"] * 1000.0,
               levee_mm=None, incl=None, incl_tendu=None, err_tendu=None,
               touche=None, detail=None)
    if r["ep"] > 0.005:
        out["etat"] = "ik_inatteignable"
        return out

    c = _pc.corps(m, D, vue=vue)
    try:
        # Pas de passage par `ciel` : cette posture est a la verticale des
        # cases, le bras survolerait le plateau pour rien. Mesure : avec
        # ciel le TCP monte a x = 323 mm, en plein sur le plateau qui va de
        # 66 a 334, et le jeu tombe a 77 mm ; sans lui le bras reste a
        # 233 mm du plateau. On va donc du repos directement a la pose.
        n = int(cf["n_haut"])
        etapes = [_t.c_ouverte(side), cible]
        prec = etapes[0]
        c.rampe(prec, n, 0)
        for suiv in etapes[1:]:
            for q, _pen in [(_t._droite(side, prec, suiv, n)[0], None)]:
                for qq in q:
                    c.rampe(qq, int(cf["pas"]), 0)
            prec = suiv
        c.rampe(_t.c_doigts(side, _t.MAINS[side].serrer_a(max(ouv, 1e-6))[0]),
                int(cf["pas"]), int(cf["tenue"]))
    finally:
        c.liberer()
        if hasattr(c, "fermer"):
            c.fermer()
    return out


if __name__ == "__main__":
    import sys
    vue = "--vue" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    cibles = ([case_perfusion()] if args and args[0] == "porter"
              else [int(a) for a in args] if args
              else sorted(_c.CASES) + [case_perfusion()])
    print(f"{'case':>5}{'objet':>22}{'bras':>7}{'etat':>18}{'tenu':>6}"
          f"{'levee_mm':>10}{'pts':>5}{'pts_tendu':>11}")
    for k in cibles:
        r = saisir_case(k, vue=vue)
        lv = f"{r['levee_mm']:.1f}" if r["levee_mm"] is not None else "-"
        print(f"{k:>5}{str(r['objet']):>22}{str(r['bras']):>7}{r['etat']:>18}"
              f"{str(r['tenu']):>6}{lv:>10}{r['pts']:>5}{r['pts_tendu']:>11}")

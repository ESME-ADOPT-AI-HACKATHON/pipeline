#!/usr/bin/env python3
"""Pont entre la vision et la brique trajectoire.

    SCENE=scene_medicale.xml python3 vision.py --table
    SCENE=scene_medicale.xml python3 vision.py --simu
    SCENE=scene_medicale.xml python3 vision.py --simu --bruit 5 3
    SCENE=scene_medicale.xml python3 vision.py --json detections.json
    SCENE=scene_medicale.xml python3 vision.py --json detections.json --vue

Contrat d'entree, un objet detecte par entree du tableau JSON :

    [{"nom": "rouleau", "case": 8, "xyz": [0.21, 0.02, 0.55], "angle": 0.0}]

    nom     la reference, telle qu'ecrite dans fiches_objets.json
    case    le numero de compartiment, 1 a 9
    xyz     le CENTRE de l'objet dans le repere camera, en metres
    angle   le lacet de l'objet dans le repere plateau, en degres

L'angle est modulo 180 pour une reference dont le point de prise est au
centre, parce qu'un demi-tour ne change alors rien. Il doit etre ORIENTE,
modulo 360, pour une reference dont le point de prise est decale : la
seringue se saisit a 9 mm du centre vers le poussoir, donc confondre les deux
bouts deplace la visee de 18 mm. `--table` dit lesquelles sont concernees.

Ce que la vision n'a pas a fournir : le point de prise, la largeur de prise,
la hauteur, le serrage. Tout ca appartient a la reference et vient de la
fiche. Le point de prise n'est pas le centre de l'objet, la seringue se saisit
a 9 mm du centre de son corps et les ciseaux pres du pivot ; le pont applique
cet ecart lui-meme, tourne par l'angle detecte.

Repere plateau et repere monde ne different que d'une translation, le torse
n'ayant aucune rotation, donc un angle est le meme dans les deux.

Deux reglages a verifier avec le pole vision avant de croire un chiffre
----------------------------------------------------------------------
CAMERA      quel corps porte la camera qui regarde le plateau.
CONVENTION  "optique" : z devant, x a droite, y en bas, ce que publient les
            cameras de profondeur sur leur frame optique.
            "corps"   : x devant, y a gauche, z en haut, convention ROS.
            La difference est une rotation entiere, donc une erreur ici ne se
            voit pas sur un petit decalage, elle envoie l'objet ailleurs.

`--table` imprime, pour chaque objet de la scene, ce que la vision DEVRAIT
renvoyer. C'est avec ca qu'on verifie la convention : si les xyz du pole
vision ressemblent a cette colonne, le reglage est bon.

Hauteur
-------
Par defaut le z du point de prise vient du compartiment et de la fiche, pas de
la vision : la hauteur du plateau est connue par construction, c'est l'axe le
plus bruite d'une camera de profondeur, et `dzg` gere deja la remontee du TCP.
`--z_vision` prend quand meme le z mesure, pour comparer.
"""
import argparse
import dataclasses
import json
import math
import pathlib
import sys

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

CAMERA = "Body_Depth_Camera_Link"
CONVENTION = "optique"
# Au-dela de cet ecart centre vers point de prise, la reference n'est plus
# symetrique par demi-tour et son angle doit etre oriente, modulo 360.
SEUIL_SYM = 0.002


# ---- camera ---------------------------------------------------------------

def _pose_camera():
    d = mujoco.MjData(T.M)
    mujoco.mj_resetDataKeyframe(T.M, d, 0)
    mujoco.mj_forward(T.M, d)
    b = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_BODY, CAMERA)
    if b < 0:
        # Pas sys.exit : importe par le pipeline, voir api.py.
        raise RuntimeError(f"corps {CAMERA} absent du modele. "
                           f"Corriger CAMERA dans vision.py")
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def _opt_vers_corps(p):
    """Frame optique (z devant, x droite, y bas) vers frame corps MuJoCo
    (x devant, y gauche, z haut)."""
    return np.array([p[2], -p[0], -p[1]])


def _corps_vers_opt(p):
    return np.array([-p[1], -p[2], p[0]])


def camera_vers_monde(p):
    p = np.asarray(p, float)
    pc, R = _pose_camera()
    return pc + R @ (_opt_vers_corps(p) if CONVENTION == "optique" else p)


def monde_vers_camera(p):
    pc, R = _pose_camera()
    q = R.T @ (np.asarray(p, float) - pc)
    return _corps_vers_opt(q) if CONVENTION == "optique" else q


# ---- ce que chaque reference est, geometriquement -------------------------

def _nominal():
    """Par reference : lacet nominal, rotation nominale, ecart centre vers
    point de prise dans le repere de l'objet, et hauteur du point de prise.

    Releve une fois sur la scene. Ce sont des proprietes de la reference, au
    meme titre que le diametre de prise : la vision n'a pas a les connaitre.
    """
    d = mujoco.MjData(T.M)
    mujoco.mj_resetDataKeyframe(T.M, d, 0)
    mujoco.mj_forward(T.M, d)
    out = {}
    for k in sorted(C.CASES):
        nom = C.CASES[k]["nom"]
        b = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_BODY, nom)
        if b < 0:
            continue
        R = d.xmat[b].reshape(3, 3).copy()
        s = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_SITE, f"{nom}_prise")
        pr = P.PRISES[nom]
        if s >= 0:
            offset = R.T @ (d.site_xpos[s] - d.xpos[b])
            z_prise = float(d.site_xpos[s][2])
        else:
            offset = np.zeros(3)
            z_prise = float(P.pose_case(k, pr)[2])
        out[nom] = dict(case=k, psi=float(math.atan2(R[1, 0], R[0, 0])), R=R,
                        offset=offset, z_prise=z_prise,
                        centre=d.xpos[b].copy(), angle=float(pr.angle))
    return out


NOMINAL = _nominal()


# ---- detection vers prise -------------------------------------------------

def prise_vue(det, z_vision=False):
    """(case, Prise, point de prise monde) pour une detection.

    Un lacet detecte psi fait tourner l'objet de dpsi = psi - psi_nominal.
    L'ecart centre vers point de prise tourne avec lui, et l'angle des mors
    tourne EN SENS INVERSE : l'angle se mesure de +y vers +x, donc une
    rotation de l'objet de +dpsi le fait passer de a a a - dpsi.
    """
    nom = det["nom"]
    if nom not in NOMINAL:
        raise KeyError(f"reference inconnue : {nom}. Connues : {sorted(NOMINAL)}")
    n = NOMINAL[nom]
    case = int(det.get("case", n["case"]))
    base = P.PRISES[nom]

    dpsi = math.radians(float(det["angle"])) - n["psi"]
    dpsi = (dpsi + math.pi) % (2.0 * math.pi) - math.pi
    if float(np.linalg.norm(n["offset"][:2])) < SEUIL_SYM:
        # reference symetrique par demi-tour : on ramene dans (-90, 90], sinon
        # un angle rendu modulo 180 ferait croire a une rotation d'un demi-tour
        dpsi = (dpsi + math.pi / 2.0) % math.pi - math.pi / 2.0
    c, s = math.cos(dpsi), math.sin(dpsi)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = camera_vers_monde(det["xyz"]) + Rz @ n["R"] @ n["offset"]
    if not z_vision:
        pos[2] = n["z_prise"]

    angle = (base.angle - math.degrees(dpsi)) % 180.0
    ouv, limite = P.ouverture_dispo(case, pos[:2], angle)
    pr = dataclasses.replace(base, angle=angle, ouv_pre=ouv)
    return case, pr, pos, limite


def prendre_vu(det, vue=False, objet=None, z_vision=False):
    """Saisit l'objet d'une detection. Meme machine a etats que prendre()."""
    case, pr, pos, _ = prise_vue(det, z_vision)
    return P.prendre(case, pr, vue=vue, objet=objet, pos=pos)


# ---- detections fabriquees depuis la scene, pour tester sans la vision ----

def detections_simulees(bruit_mm=0.0, bruit_deg=0.0, graine=20261203, cases=None):
    """Ce que la vision renverrait si elle voyait la scene parfaitement, plus
    un bruit optionnel. Sert a tester toute la chaine avant que la vision
    tourne, et a mesurer ce que coute une erreur de detection."""
    rng = np.random.default_rng(graine)
    out = []
    for nom, n in NOMINAL.items():
        if cases is not None and n["case"] not in cases:
            continue
        p = n["centre"].copy()
        psi = math.degrees(n["psi"])
        if bruit_mm:
            a = rng.uniform(0.0, 2.0 * math.pi)
            r = rng.uniform(0.0, bruit_mm / 1000.0)
            p[0] += r * math.cos(a)
            p[1] += r * math.sin(a)
        if bruit_deg:
            psi += rng.uniform(-bruit_deg, bruit_deg)
        mod = 180.0 if float(np.linalg.norm(n["offset"][:2])) < SEUIL_SYM else 360.0
        out.append(dict(nom=nom, case=n["case"],
                        xyz=[round(float(v), 5) for v in monde_vers_camera(p)],
                        angle=round(psi % mod, 2)))
    return out


# ---- sorties --------------------------------------------------------------

def table():
    print(f"camera {CAMERA}, convention {CONVENTION}")
    pc, _ = _pose_camera()
    print(f"camera en monde {np.round(pc, 4).tolist()}\n")
    print("ce que la vision devrait renvoyer pour la scene au repos :\n")
    print(f"  {'nom':<22}{'case':>5}{'xyz camera (m)':>30}{'angle':>8}"
          f"{'modulo':>8}{'ecart centre->prise':>22}")
    asym = []
    for nom, n in NOMINAL.items():
        xyz = monde_vers_camera(n["centre"])
        off = n["offset"] * 1000.0
        sym = float(np.linalg.norm(n["offset"][:2])) < SEUIL_SYM
        if not sym:
            asym.append(nom)
        mod = 180.0 if sym else 360.0
        print(f"  {nom:<22}{n['case']:5d}"
              f"{np.round(xyz, 4).tolist()!s:>30}"
              f"{math.degrees(n['psi']) % mod:8.2f}{mod:8.0f}"
              f"{np.round(off, 1).tolist()!s:>22}")
    print("\n  ecart centre vers point de prise en mm, repere de l'objet : "
          "applique par le pont, pas par la vision")
    if asym:
        print(f"  angle ORIENTE, modulo 360, exige pour : {', '.join(asym)}")


def essais(dets, vue=False, z_vision=False):
    print(f"  {'nom':<22}{'case':>5}{'bras':>7}{'angle':>8}{'ouv_pre':>9}"
          f"{'ecart_nominal':>15}{'err_mm':>8}{'levee_mm':>10}{'pts':>5}  etat")
    for det in dets:
        nom = det["nom"]
        case, pr, pos, lim = prise_vue(det, z_vision)
        nomi = P.pose_case(case, P.PRISES[nom])
        ec = float(np.linalg.norm(pos - nomi)) * 1000.0
        r = P.prendre(case, pr, vue=vue, objet=nom, pos=pos)
        g = lambda k, d="-": (f"{r[k]:.1f}" if k in r else d)
        print(f"  {nom:<22}{case:5d}{r.get('side','-'):>7}{pr.angle:8.2f}"
              f"{pr.ouv_pre*1000:9.2f}{ec:13.2f}mm{g('err_mm'):>8}"
              f"{g('levee_mm'):>10}{str(r.get('pts','-')):>5}  {r['etat']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--simu", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--bruit", nargs=2, type=float, metavar=("MM", "DEG"),
                    default=[0.0, 0.0])
    ap.add_argument("--cases", type=int, nargs="*")
    ap.add_argument("--vue", action="store_true")
    ap.add_argument("--z_vision", action="store_true")
    ap.add_argument("--ecrire", help="ecrit les detections simulees dans un JSON")
    a = ap.parse_args()

    if a.table or not (a.simu or a.json):
        table()
        if not (a.simu or a.json):
            sys.exit(0)

    if a.json:
        dets = json.loads(pathlib.Path(a.json).read_text())
        if isinstance(dets, dict):
            dets = [dets]
        print(f"\n{len(dets)} detections lues dans {a.json}")
    else:
        dets = detections_simulees(a.bruit[0], a.bruit[1], cases=a.cases)
        print(f"\ndetections simulees depuis la scene, bruit "
              f"{a.bruit[0]:.0f} mm et {a.bruit[1]:.0f} deg")
        if a.ecrire:
            pathlib.Path(a.ecrire).write_text(json.dumps(dets, indent=2) + "\n")
            print(f"ecrites dans {a.ecrire}")
    print()
    essais(dets, vue=a.vue, z_vision=a.z_vision)

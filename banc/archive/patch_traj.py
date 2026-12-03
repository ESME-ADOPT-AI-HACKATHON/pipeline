#!/usr/bin/env python3
"""Bascule la planification en approche par le dessus sur les 9 cases.

    python3 patch_traj.py

Trois fichiers : tars.py pour les points de passage, config.py pour les
reglages, prendre.py pour le point d'entree. Sauvegarde en .traj.
"""
import re, shutil, sys

APPROCHE = '''    app = pr.get("approche", "lateral")
    if app == "epaule":
        u = pg - D.xpos[bid(f"{side}_shoulder_yaw_link")]
        u[2] = 0.0
    elif app == "dessus":
        # Angle des mors, en degres : 0 = ouverture selon y, 90 = selon x.
        # Il est impose par la CASE et non par l'objet. Les mors ne font que
        # 29 mm d'epaisseur contre (ouverture + 32) mm de large : on les
        # presente en travers, le petit cote de la case prenant l'epaisseur.
        a = np.radians(float(pr.get("angle", 0.0)))
        u = np.array([np.sin(a), np.cos(a), 0.0])
    else:
        u = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
'''

POINTS = '''    haut = pos[2] + pr["demi_h"]
    NS = int(C.TRAJ["points"])
    if app == "dessus":
        # Transit a hauteur absolue au-dessus du fond du plateau, la meme pour
        # les neuf cases : le bras passe au-dessus de tout le monde, objets
        # compris. Plus de deport lateral, il n'a plus d'objet quand on arrive
        # par le dessus, et la descente reste strictement dans l'axe de la
        # case. Le fond se deduit de l'objet lui-meme, qui y est pose.
        z_t = pos[2] - pr["demi_h"] + C.TRANSIT
        e_lat = np.array([pd[0], pd[1], z_t])
        e_pre = np.array([pd[0], pd[1], min(z_t, haut + P["h_pre"])])
        e_lev = np.array([pp[0], pp[1], z_t])
    else:
        e_lat = np.array([pos[0], pos[1] + s * P["deport"], haut + P["h_survol"]])
        e_pre = np.array([pd[0], pd[1], haut + P["h_pre"]])
        e_lev = pp + np.array([0, 0, P["h_levee"]])
'''

TETE = '''from dataclasses import dataclass, asdict
import sys
import numpy as np
import mujoco
import tars as T
import build_scene as B
import config as C

# Enfoncement de l'objet dans un compartiment et jeu de pose, repris de
# build_scene.py. Si la geometrie du plateau change, c'est le seul couplage.
CREUX = 0.010
JEU = 0.001

SEUIL_IK = 0.010        # au-dela, la pose n'est pas atteinte
SEUIL_LEVEE = 0.050     # levee minimale pour parler de prise, en metres
SEUIL_INCL = 25.0       # inclinaison maxi de l'objet en main, en degres

# Numero de case vers site. Les sites sont solidaires du plateau, donc leur
# pose est connue par construction en simulation comme sur le robot.
CASES = {k: f"comp_{k}" for k in C.CASES}


@dataclass
class Prise:
    """Fiche de prise d'une reference d'objet. Tout ce que la saisie doit
    savoir de l'objet, et rien de ce que seule la simulation connait."""
    diam: float                 # diametre de prehension, m
    demi_h: float               # demi hauteur, m
    dzg: float = 0.0            # hauteur de prise au-dessus du centre, m
    marge: float = 0.0          # sans objet sur une pince parallele
    approche: str = "dessus"    # "dessus", "lateral" ou "epaule"
    roulis: float = 0.0         # roulis de la main autour de l'axe d'approche
    poche: tuple = None         # (dx, dy, dz), optionnel
    serrage: float = 0.0        # surplus de fermeture, 0 = valeur globale
    angle: float = 0.0          # angle des mors en degres, impose par la case


def prises_du_banc():
    """Fiche par case, reconstituee depuis config.CASES et la geometrie de la
    pince. Une seule source de verite, pas deux jeux de valeurs qui derivent."""
    p = {}
    for k in sorted(C.CASES):
        _W, _D, _ouv, ang, dia, h = B.geom_case(k)
        p[C.CASES[k]["nom"]] = Prise(diam=dia, demi_h=h / 2.0, angle=ang)
    return p


PRISES = prises_du_banc()

# Case ou se trouve chaque objet, pour les essais. En vrai c'est la vision
# qui fournit ce lien.
CASE_DE = {C.CASES[k]["nom"]: k for k in C.CASES}
'''

ESSAIS = '''        essais = [(k, C.CASES[k]["nom"]) for k in sorted(C.CASES)]
'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    t = open("tars.py").read()
    if 'pr.get("angle"' in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    t = un(r'    app = pr\.get\("approche", "lateral"\)\n.*?\n        u = np\.array\(\[0\.0, -1\.0 if side == "left" else 1\.0, 0\.0\]\)\n',
           APPROCHE, t, "tars.py : axe d'ouverture pris sur l'angle de la case")
    t = un(r'    haut = pos\[2\] \+ pr\["demi_h"\]\n    NS = int\(C\.TRAJ\["points"\]\)\n'
           r'    e_lat = .*?\n    e_pre = .*?\n    e_lev = .*?\n',
           POINTS, t, "tars.py : transit absolu, descente dans l'axe de la case")
    shutil.copy("tars.py", "tars.py.traj"); open("tars.py", "w").write(t)

    c = open("config.py").read()
    c = un(r'PRISE = dict\([^)]*\)', lambda_safe(c), c, "config.py : dzg a 0, h_pre a 30 mm")
    c = un(r'^APPROCHE = \{[^}]*\}', 'APPROCHE = {}   # approche par case, voir prendre.PRISES',
           c, "config.py : APPROCHE vide", re.M)
    c = un(r'^DZG = \{[^}]*\}', 'DZG = {}        # prise a mi-hauteur sur toutes les cases',
           c, "config.py : DZG vide", re.M)
    shutil.copy("config.py", "config.py.traj"); open("config.py", "w").write(c)

    p = open("prendre.py").read()
    if "build_scene as B" in p:
        sys.exit("ARRET : prendre.py deja patche. Rien ecrit.")
    p = un(r'from dataclasses import.*?\nCASE_DE = \{[^}]*\}\n', TETE, p,
           "prendre.py : 9 cases, fiches reconstituees, angle des mors")
    p = un(r'        essais = \[\(CASE_DE\[n\], n\) for n in T\.DIAM\]\n', ESSAIS, p,
           "prendre.py : boucle sur les 9 cases")
    shutil.copy("prendre.py", "prendre.py.traj"); open("prendre.py", "w").write(p)
    print("tars.py, config.py et prendre.py patches, sauvegardes en .traj")


def lambda_safe(c):
    m = re.search(r'PRISE = dict\(([^)]*)\)', c, re.S)
    if not m:
        sys.exit("ARRET : PRISE introuvable dans config.py")
    corps = m.group(1)
    corps = re.sub(r'dzg=[\d.]+', 'dzg=0.0', corps)
    corps = re.sub(r'h_pre=[\d.]+', 'h_pre=0.03', corps)
    return "PRISE = dict(" + corps + ")"


if __name__ == "__main__":
    main()

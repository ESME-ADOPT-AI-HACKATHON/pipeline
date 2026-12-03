#!/usr/bin/env python3
"""Fait lire fiches_objets.json par prendre.py.

    python3 patch_fiches.py

Sans ca, prises_du_banc() fabrique les neuf fiches depuis geom_case(), donc
depuis les cylindres de test : la pince vise 42 mm sur une seringue de 22, et
elle vise le centre de la case alors que la seringue se prend au milieu de son
corps, 9 mm plus loin.

Apres cette patch, une case qui a une entree dans fiches_objets.json prend ses
cotes de la fiche, les autres gardent leur cylindre. Si le fichier n'existe pas,
rien ne change : le banc marche comme avant.

Deux points de conception
-------------------------
Le point de prise remplace le centre de la case, et pas seulement le diametre.
plan_prise(pos, pr) documente `pos` comme un point en repere monde fourni par
l'appelant, pose_case n'en est qu'un fournisseur parmi d'autres : lui en donner
un autre est l'usage prevu, pas un detournement.

demi_h n'est plus la demi hauteur de l'objet mais la hauteur du TCP au-dessus
du fond de la case, dzg compris. C'est ce que plan_prise en fait reellement :
z_t = pos_z - demi_h + TRANSIT, soit le fond plus TRANSIT. La grandeur garde
donc son role, elle est juste mesuree a partir du bon point.

dzg remonte le TCP au-dessus du point de prise. Les quatre objets modelises
sont plats, ils se prennent entre 6 et 16 mm au-dessus du fond, et les mors
descendent 33 mm sous le TCP : sans cette remontee ils traverseraient le
plateau. Les mors faisant 66 mm de long, on saisit avec leur partie basse.

Sauvegarde dans prendre.py.avant_fiches.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "prendre.py"

VIEUX_IMP = """from dataclasses import dataclass, asdict
import sys
import numpy as np
import mujoco"""
NEUF_IMP = """from dataclasses import dataclass, asdict
import json
import pathlib
import sys
import numpy as np
import mujoco"""

VIEUX_CASES = '''CASES = {k: f"comp_{k}" for k in C.CASES}'''
NEUF_CASES = '''CASES = {k: f"comp_{k}" for k in C.CASES}

# Fiches des objets modelises, ecrites par fiches_objets.py depuis le depot
# thomas et la scene generee. Absent = toutes les cases gardent le cylindre de
# test de build_scene.py. Une case presente ici prend son diametre, son angle
# de mors et surtout son POINT de prise de la fiche : la seringue se saisit au
# milieu de son corps, 9 mm du centre de sa case, pas au centre.
_f = pathlib.Path(__file__).resolve().parent / "fiches_objets.json"
FICHES = json.loads(_f.read_text()) if _f.exists() else {}'''

VIEUX_PRISES = '''def prises_du_banc():
    """Fiche par case, reconstituee depuis config.CASES et la geometrie de la
    pince. Une seule source de verite, pas deux jeux de valeurs qui derivent."""
    p = {}
    for k in sorted(C.CASES):
        _W, _D, _ouv, ang, dia, h = B.geom_case(k)
        p[C.CASES[k]["nom"]] = Prise(diam=dia, demi_h=h / 2.0, angle=ang)
    return p'''

NEUF_PRISES = '''def prises_du_banc():
    """Fiche par case. Un objet modelise prend ses cotes de fiches_objets.json,
    une case sans objet modelise garde le cylindre de test de geom_case().
    Une seule source de verite dans les deux cas, pas deux jeux de valeurs qui
    derivent."""
    p = {}
    for k in sorted(C.CASES):
        nom = C.CASES[k]["nom"]
        _W, _D, _ouv, ang, dia, h = B.geom_case(k)
        fi = FICHES.get(nom)
        if fi is None:
            p[nom] = Prise(diam=dia, demi_h=h / 2.0, angle=ang)
        else:
            # serrage : None = valeur globale PRISE["serrage"], une valeur
            # minuscule = ne pas serrer du tout, pour un objet mou deja pince.
            # dzg remonte le TCP pour que le bout des mors rase le fond de la
            # case au lieu de le traverser : les objets modelises sont plats et
            # les mors descendent 33 mm sous le TCP.
            p[nom] = Prise(diam=fi["diam"], demi_h=fi["demi_h"],
                           dzg=fi["dzg"], angle=fi["angle"],
                           serrage=fi["serrage"] or 0.0)
    return p'''

VIEUX_POSE = '''    s = T.sid(nom)
    if s < 0:
        return None
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    mujoco.mj_forward(T.M, T.D)
    p = T.D.site_xpos[s].copy()
    creux = CREUX if nom.startswith("comp") else 0.0
    return np.array([p[0], p[1], p[2] - creux + prise.demi_h + JEU])'''

NEUF_POSE = '''    s = T.sid(nom)
    if s < 0:
        return None
    fi = FICHES.get(C.CASES[case]["nom"]) if case in C.CASES else None
    if fi is not None:
        # Point de prise releve sur le site {nom}_prise de la scene generee,
        # donc deja place et oriente comme l'objet. Rien a reconstruire.
        return np.array(fi["pos"], float)
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    mujoco.mj_forward(T.M, T.D)
    p = T.D.site_xpos[s].copy()
    creux = CREUX if nom.startswith("comp") else 0.0
    return np.array([p[0], p[1], p[2] - creux + prise.demi_h + JEU])'''

REMPL = [(VIEUX_IMP, NEUF_IMP), (VIEUX_CASES, NEUF_CASES),
         (VIEUX_PRISES, NEUF_PRISES), (VIEUX_POSE, NEUF_POSE)]


def main():
    if not F.exists():
        sys.exit("prendre.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "FICHES" in s:
        sys.exit("deja greffe, rien a faire")
    for vieux, _ in REMPL:
        if s.count(vieux) != 1:
            sys.exit(f"ancrage trouve {s.count(vieux)} fois au lieu d'une :\n"
                     f"{vieux[:70]}")
    for vieux, neuf in REMPL:
        s = s.replace(vieux, neuf, 1)
    (ICI / "prendre.py.avant_fiches").write_text(F.read_text())
    F.write_text(s)
    print("prendre.py greffe, sauvegarde dans prendre.py.avant_fiches")
    print("essayer :  SCENE=scene_medicale.xml python3 voir_traj.py 1 --muet")


if __name__ == "__main__":
    main()

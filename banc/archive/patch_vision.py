#!/usr/bin/env python3
"""Permet a prendre() de recevoir une position venue d'ailleurs que du plateau.

    python3 patch_vision.py

`prendre(case, prise)` reconstruit aujourd'hui le point de prise depuis le site
du compartiment et la fiche, sans jamais lire la pose vraie de l'objet. C'est
la bonne regle par defaut, parce que sur le robot la pose vraie n'existe pas.

Quand la vision tourne, elle existe. On ajoute donc un argument `pos`
optionnel : absent, rien ne change et tout le banc se comporte comme avant ;
fourni, c'est lui qui sert de point de prise. vision.py s'en sert, et c'est le
seul appelant qui le remplit.

Une ligne de signature et une ligne de corps, rien d'autre.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "prendre.py"

VIEUX = '''def prendre(case, prise, vue=False, objet=None, apres_reset=None):'''
NEUF = '''def prendre(case, prise, vue=False, objet=None, apres_reset=None, pos=None):'''

VIEUX2 = '''    pos = pose_case(case, prise)
    if pos is None:'''
NEUF2 = '''    # pos fourni = point de prise mesure par la vision, voir vision.py.
    # Absent, on le reconstruit depuis le compartiment comme avant.
    pos = pose_case(case, prise) if pos is None else np.asarray(pos, float)
    if pos is None:'''


def main():
    if not F.exists():
        sys.exit("prendre.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "apres_reset=None, pos=None" in s:
        sys.exit("deja greffe, rien a faire")
    for v in (VIEUX, VIEUX2):
        if s.count(v) != 1:
            sys.exit(f"ancrage trouve {s.count(v)} fois au lieu d'une")
    (ICI / "prendre.py.avant_vision").write_text(s)
    F.write_text(s.replace(VIEUX, NEUF, 1).replace(VIEUX2, NEUF2, 1))
    print("prendre.py greffe, sauvegarde dans prendre.py.avant_vision")
    print("verifier :")
    print("  SCENE=scene_medicale.xml python3 prendre.py      # inchange")
    print("  SCENE=scene_medicale.xml python3 vision.py --table")


if __name__ == "__main__":
    main()

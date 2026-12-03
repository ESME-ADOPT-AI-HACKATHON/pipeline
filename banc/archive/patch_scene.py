#!/usr/bin/env python3
"""Rend la scene chargee par tars.py choisissable, par la variable SCENE.

    python3 patch_scene.py

objets_medicaux.py de l'equipe genere scene_medicale.xml, qui est scene_tars.xml
avec les objets modelises a la place des cylindres de test et le robot pris dans
g1_tars_medical.xml. Mais tars.py charge "scene_tars.xml" en dur, donc aucun
outil du banc ne peut ouvrir cette scene.

Apres cette patch :

    python3 voir_traj.py 1 --physique                      cylindres de test
    SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique    objets modelises

Le defaut ne change pas, donc tout ce qui existe continue de tourner a
l'identique. build_scene.py n'est pas touche : il doit rester sur
scene_tars.xml, c'est lui qui la regenere.

Sauvegarde dans tars.py.avant_scene.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "tars.py"

VIEUX_IMP = ("import mujoco, mujoco.viewer, numpy as np, ik, mains, "
             "pilote_corps, config as C, sys, time")
NEUF_IMP = ("import mujoco, mujoco.viewer, numpy as np, ik, mains, "
            "pilote_corps, config as C, os, sys, time")

VIEUX = 'M = mujoco.MjModel.from_xml_path("scene_tars.xml")'
NEUF = '''# Scene chargee. La variable d'environnement SCENE permet d'ouvrir une autre
# scene sans toucher au code, en particulier scene_medicale.xml, generee par
# objets_medicaux.py avec les objets modelises :
#   SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique
SCENE = os.environ.get("SCENE", "scene_tars.xml")
M = mujoco.MjModel.from_xml_path(SCENE)'''


def main():
    if not F.exists():
        sys.exit("tars.py introuvable : lancer depuis le dossier mujoco de PC-simu")
    s = F.read_text()
    if "os.environ.get(\"SCENE\"" in s:
        sys.exit("deja greffe, rien a faire")
    for vieux in (VIEUX_IMP, VIEUX):
        if s.count(vieux) != 1:
            sys.exit(f"ancrage trouve {s.count(vieux)} fois au lieu d'une :\n{vieux[:60]}")
    s = s.replace(VIEUX_IMP, NEUF_IMP, 1).replace(VIEUX, NEUF, 1)
    (ICI / "tars.py.avant_scene").write_text(F.read_text())
    F.write_text(s)
    print("tars.py greffe, sauvegarde dans tars.py.avant_scene")
    print("essayer :  SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique")


if __name__ == "__main__":
    main()

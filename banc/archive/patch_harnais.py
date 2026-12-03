#!/usr/bin/env python3
"""Ajoute HARNAIS=1 au choix de scene de tars.py.

    python3 patch_harnais.py

Le plateau est maintenant tenu par le bas : c'est deja ce que modelise le banc,
puisque `plateau.xml` est inclus dans `torso_link` sans articulation. Le harnais
a sangles reste une piste, mesuree comme infaisable au coin avant du plateau, et
il faut pouvoir le rallumer sans editer de fichier.

Apres cette greffe, n'importe quel outil du banc, voir_traj, prendre, marges,
diag_*, s'ouvre avec ou sans sangles selon une variable d'environnement :

    SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique
    HARNAIS=1 SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique

La regle est volontairement bete : HARNAIS=1 remplace scene_X.xml par
scene_X_harnais.xml. Ce fichier est ecrit par make_harnais.py, qui insere les
plaques de scene/sangles.py du depot thomas et ne touche a rien d'autre. Si le
fichier manque, on s'arrete avec la commande a lancer plutot que de tourner en
silence sans les sangles, ce qui donnerait un jeu faussement positif.

Greffe dans tars.py et nulle part ailleurs : tous les outils du banc importent
tars et lisent tars.SCENE, donc une seule ligne couvre tout le banc.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "tars.py"

VIEUX = '''SCENE = os.environ.get("SCENE", "scene_tars.xml")
M = mujoco.MjModel.from_xml_path(SCENE)'''

NEUF = '''SCENE = os.environ.get("SCENE", "scene_tars.xml")
# HARNAIS=1 ouvre la meme scene avec les deux plaques de sangle du harnais.
# Sans lui, le plateau est simplement soude au torse, ce qui modelise un
# plateau tenu par le bas. Les scenes _harnais sont ecrites par
# make_harnais.py depuis scene/sangles.py du depot thomas ; on s'arrete si
# elles manquent, parce que tourner sans les sangles donnerait un jeu
# faussement positif.
if os.environ.get("HARNAIS", "") not in ("", "0"):
    _sh = SCENE[:-4] + "_harnais.xml" if SCENE.endswith(".xml") else SCENE + "_harnais"
    if not os.path.exists(_sh):
        sys.exit(f"HARNAIS=1 mais {_sh} est absent.\\n"
                 f"  python3 make_harnais.py")
    SCENE = _sh
M = mujoco.MjModel.from_xml_path(SCENE)'''


def main():
    if not F.exists():
        sys.exit("tars.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "HARNAIS" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(VIEUX) != 1:
        sys.exit(f"ancrage trouve {s.count(VIEUX)} fois au lieu d'une")
    (ICI / "tars.py.avant_harnais").write_text(s)
    F.write_text(s.replace(VIEUX, NEUF, 1))
    print("tars.py greffe, sauvegarde dans tars.py.avant_harnais")
    print("verifier :")
    print("  python3 make_harnais.py")
    print("  HARNAIS=1 SCENE=scene_medicale.xml python3 diag_harnais.py 8")
    print("  SCENE=scene_medicale.xml python3 marges.py        # inchange")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ne plante plus quand le corps d'un objet n'existe pas dans la scene.

    python3 patch_objet_absent.py

tars.executer ne renvoie `levee` et `incl` que si le corps portant le nom de
la case existe (`if B >= 0`). prendre() les lit sans verifier, donc des qu'une
case est nommee d'apres un objet que la scene ne contient pas, la campagne
s'arrete sur un KeyError au lieu de continuer et de le dire.

C'est arrive en branchant les nouveaux objets : la case 3 est nommee gants et
la case 6 pansement_compressif, et le generateur n'a pose aucun corps portant
ces noms. Le cas est legitime, il doit se lire dans le tableau.

Nouvel etat : `objet_absent`. Il veut dire que config.CASES et la scene
generee ne sont pas d'accord sur le nom du corps, pas que la prise a rate.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "prendre.py"

VIEUX = '''    if objet is not None:
        base.update(levee_mm=r["levee"] * 1000.0, incl=r["incl"])'''

NEUF = '''    if objet is not None:
        if "levee" not in r:
            # executer ne mesure la levee que si le corps existe. Pas de corps
            # de ce nom dans la scene : config.CASES et la scene generee se
            # contredisent, ce n'est pas un echec de prise.
            return dict(base, etat="objet_absent")
        base.update(levee_mm=r["levee"] * 1000.0, incl=r["incl"])'''


def main():
    if not F.exists():
        sys.exit("prendre.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "objet_absent" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(VIEUX) != 1:
        sys.exit(f"ancrage trouve {s.count(VIEUX)} fois au lieu d'une")
    (ICI / "prendre.py.avant_absent").write_text(s)
    F.write_text(s.replace(VIEUX, NEUF, 1))
    print("prendre.py greffe, sauvegarde dans prendre.py.avant_absent")
    print("  SCENE=scene_medicale.xml python3 prendre.py")


if __name__ == "__main__":
    main()

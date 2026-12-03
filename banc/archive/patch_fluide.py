#!/usr/bin/env python3
"""--libre coupe l'arret a la fermeture sans fermer la vue dans la foulee.

    python3 patch_fluide.py

`voir_traj.py --physique` s'arrete deux fois : une fois juste avant que la
pince se ferme, pour imprimer l'ecart de visee, et une fois a la fin avant de
fermer la fenetre. `--libre` enlevait les deux, donc le mouvement devenait
fluide mais la fenetre disparaissait aussitot la levee finie.

Apres la greffe, `--libre` ne coupe plus que le premier arret, ce qui est
exactement ce que sa ligne de documentation annonce deja. On voit descente,
fermeture et levee d'un seul tenant, puis la vue attend.

    SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique --libre
    SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique --libre --ralenti 4
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "voir_traj.py"

VIEUX = '''    if stop:
        input("  entree pour fermer la vue...")'''
NEUF = '''    # Toujours, meme avec --libre : celui-ci ne coupe que l'arret a la
    # fermeture, sinon la fenetre se refermerait sur la fin de la levee.
    input("  entree pour fermer la vue...")'''

VIEUX_DOC = '''    python3 voir_traj.py 5 --physique --libre   sans arret a la fermeture'''
NEUF_DOC = '''    python3 voir_traj.py 5 --physique --libre   descente, fermeture et levee
                                               d'un trait, sans arret'''


def main():
    if not F.exists():
        sys.exit("voir_traj.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "meme avec --libre" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(VIEUX) != 1:
        sys.exit(f"ancrage trouve {s.count(VIEUX)} fois au lieu d'une")
    (ICI / "voir_traj.py.avant_fluide").write_text(s)
    F.write_text(s.replace(VIEUX, NEUF, 1).replace(VIEUX_DOC, NEUF_DOC, 1))
    print("voir_traj.py greffe, sauvegarde dans voir_traj.py.avant_fluide")
    print("  SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique --libre")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ajoute un ralenti au mode --physique de voir_traj.py.

    python3 patch_ralenti.py

    python3 voir_traj.py 1 --physique --lent           temps reel
    python3 voir_traj.py 1 --physique --ralenti 3      trois fois plus lent

Le rendu de patch_visee2.py ne dessine qu'un pas sur 12 et ne dort pas avant la
fermeture : c'etait fait pour traverser vite l'approche quand seul l'instant de
fermeture interessait. Pour juger la vrille il faut au contraire voir
l'approche et la descente. Avec --lent ou --ralenti, chaque pas est dessine et
suivi d'un sommeil de timestep x facteur.

La physique est inchangee : seul le rythme d'affichage bouge. Sans drapeau, le
comportement est celui d'avant.

Sauvegarde dans voir_traj.py.avant_ralenti.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "voir_traj.py"

A1 = '''    if "--saut" in sys.argv:
        saut = max(1, int(sys.argv[sys.argv.index("--saut") + 1]))'''
A1_N = A1 + '''
    # --lent : temps reel. --ralenti N : N fois plus lent que le temps reel.
    # Dans les deux cas chaque pas est dessine, sinon on ne voit rien.
    ralenti = 1.0 if "--lent" in sys.argv else 0.0
    if "--ralenti" in sys.argv:
        try:
            ralenti = float(sys.argv[sys.argv.index("--ralenti") + 1])
        except (IndexError, ValueError):
            ralenti = 1.0
    if ralenti:
        saut = 1'''

A2 = '''            if serre or fige:
                time.sleep(0.002)'''
A2_N = '''            if ralenti:
                time.sleep(T.M.opt.timestep * ralenti)
            elif serre or fige:
                time.sleep(0.002)'''


def main():
    if not F.exists():
        sys.exit("voir_traj.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "--ralenti" in s:
        sys.exit("deja greffe, rien a faire")
    for v, _ in ((A1, 0), (A2, 0)):
        if s.count(v) != 1:
            sys.exit(f"ancrage trouve {s.count(v)} fois au lieu d'une :\n{v[:60]}\n"
                     "patch_visee2.py a-t-il ete passe ?")
    (ICI / "voir_traj.py.avant_ralenti").write_text(s)
    F.write_text(s.replace(A1, A1_N, 1).replace(A2, A2_N, 1))
    print("voir_traj.py greffe, sauvegarde dans voir_traj.py.avant_ralenti")
    print("essayer :  SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique --lent")


if __name__ == "__main__":
    main()

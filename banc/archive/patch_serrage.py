#!/usr/bin/env python3
"""Serrage reglable par objet, depuis config.SERRAGE.

    python3 patch_serrage.py

`config.SERRAGE` existe deja mais n'est lu que par `prise_de_config`, le vieux
pont. Pour un objet modelise, `prises_du_banc` prend le serrage de la fiche
sans possibilite de le corriger, et la fiche de la compresse porte 1e-9, soit
aucun serrage : le pole objets le veut ainsi parce qu'une compresse reelle est
molle et deja comprimee. Sur une primitive rigide, zero serrage veut dire zero
force, donc l'objet glisse des que le bras bouge.

Apres la greffe, `config.SERRAGE` passe devant la fiche, par objet :

    SERRAGE = {"gaz": 0.0488}     # 4.0 mm de sur-fermeture

La valeur est un taux sur la course de la pince, 0.08194 m sur le G1-D, donc
0.0122 vaut 1 mm, 0.0244 vaut 2 mm, 0.0488 vaut 4 mm. Le serrage global de
PRISE["serrage"] reste a 0.0244 pour tout le reste.

Rien d'autre ne change : une case sans entree dans SERRAGE garde exactement le
serrage de sa fiche.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "prendre.py"
G = ICI / "config.py"

VIEUX = '''                           serrage=fi["serrage"] or 0.0,'''
NEUF = '''                           # config.SERRAGE passe devant la fiche : un
                           # objet mou en vrai est rigide ici, et sans
                           # serrage il n'y a aucune force pour le tenir.
                           serrage=getattr(C, "SERRAGE", {}).get(
                               nom, fi["serrage"] or 0.0),'''

VIEUX_C = '''SERRAGE = {}'''
NEUF_C = '''# Serrage par objet, en taux sur la course de la pince (0.08194 m sur le
# G1-D) : 0.0122 = 1 mm, 0.0244 = 2 mm. Passe devant la fiche du pole objets.
# gaz : la fiche dit 1e-9, la compresse etant molle en vrai ; ici elle est
# rigide, donc sans serrage elle glisse des que le bras bouge.
SERRAGE = {"gaz": 0.0488}'''


def main():
    if not F.exists() or not G.exists():
        sys.exit("prendre.py ou config.py introuvable : lancer depuis mujoco")
    s, sc = F.read_text(), G.read_text()
    if "config.SERRAGE passe devant" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(VIEUX) != 1:
        sys.exit(f"ancrage prendre.py trouve {s.count(VIEUX)} fois au lieu d'une")
    if sc.count(VIEUX_C) != 1:
        sys.exit(f"ancrage config.py trouve {sc.count(VIEUX_C)} fois au lieu d'une")
    (ICI / "prendre.py.avant_serrage").write_text(s)
    (ICI / "config.py.avant_serrage").write_text(sc)
    F.write_text(s.replace(VIEUX, NEUF, 1))
    G.write_text(sc.replace(VIEUX_C, NEUF_C, 1))
    print("prendre.py et config.py greffes, sauvegardes en .avant_serrage")
    print("  SCENE=scene_medicale.xml python3 prendre.py")
    print("  regler la valeur dans config.SERRAGE puis relancer, "
          "rien a regenerer")


if __name__ == "__main__":
    main()

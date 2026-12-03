#!/usr/bin/env python3
"""Fait coincider le nom de la case 6 avec le corps que le generateur y pose.

    python3 patch_case_gaz.py

objets_medicaux.py redirige un objet vers une autre case que la sienne par un
champ "case" dans OBJETS_MED :

    case_de = {n: num[str(o["case"])]["nom"] if "case" in o else n
               for n, o in OBJETS_MED.items()}

COMPRESSE porte "case": 6, donc le generateur pose un corps nomme `gaz` dans
la case 6, et l'annonce par "gaz : dans la case de pansement_compressif". Le
banc, lui, croit que la case 6 contient un cylindre de test nomme
`pansement_compressif` : il calcule la pre-ouverture sur le diametre de ce
cylindre et cherche un corps qui n'existe pas. D'ou la pince mal ouverte et
les 1000.0 mm de marges.py.

Il n'y a rien a changer dans le depot thomas. Il suffit que la case 6
s'appelle `gaz`, et alors case_de["gaz"] rend "gaz", qui est la case 6 : le
generateur y pose toujours la compresse, et le banc la reconnait.

La case 2 doit changer de nom en meme temps, parce que deux cases ne peuvent
pas porter le meme : lire_objets_test() indexe les cylindres de test par nom
de case. Elle est abandonnee, camera de pince contre le corps, donc elle garde
un cylindre de test sous un nom neutre.

Seul le champ `nom` change. Les cotes u et v sont la geometrie du plateau.

A relancer derriere, dans cet ordre :
    python3 build_scene.py
    PYTHONPATH=~/thomas_src/thomas-main/scene SCENE=$PWD python3 \\
        ~/thomas_src/thomas-main/objets/objets_medicaux.py
    python3 sans_sangles.py
    PYTHONPATH=~/thomas_src/thomas-main/scene python3 fiches_objets.py
"""
import pathlib
import re
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "config.py"

# case : (ancien nom, nouveau nom)
CHANGES = {
    2: ("gaz", "libre_2"),
    6: ("pansement_compressif", "gaz"),
}


def main():
    if not F.exists():
        sys.exit("config.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    deja = sum(1 for k, (_, neuf) in CHANGES.items()
               if re.search(rf'^\s*{k}:\s*dict\(nom="{neuf}"', s, re.M))
    if deja == len(CHANGES):
        sys.exit("deja greffe, rien a faire")
    out = s
    for k, (vieux, neuf) in CHANGES.items():
        pat = rf'(^\s*{k}:\s*dict\()nom="{re.escape(vieux)}",\s*(u=)'
        if len(re.findall(pat, out, re.M)) != 1:
            sys.exit(f'case {k} : ancrage nom="{vieux}" introuvable ou multiple')
        champ = f'nom="{neuf}",'.ljust(28)   # on garde l'alignement de u=
        out = re.sub(pat, rf'\g<1>{champ}\g<2>', out, count=1, flags=re.M)
    (ICI / "config.py.avant_case_gaz").write_text(s)
    F.write_text(out)
    print("config.py greffe, sauvegarde dans config.py.avant_case_gaz")
    for k, (vieux, neuf) in CHANGES.items():
        print(f"  case {k} : {vieux} -> {neuf}")
    print("\nregenerer, puis verifier que marges.py donne un modele en case 6 "
          "et plus de 1000.0 mm")


if __name__ == "__main__":
    main()

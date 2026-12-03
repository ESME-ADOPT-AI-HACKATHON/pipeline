#!/usr/bin/env python3
"""Reaffecte les objets aux compartiments dans config.CASES.

    python3 patch_cases.py

Le nom d'une case est la cle de tout le reste : objets_medicaux.py s'en sert
pour decider si la case recoit un objet modelise ou un cylindre de test,
fiches_objets.py pour relever la fiche, prendre.py pour choisir la prise, et
build_scene.py l'ecrit dans cases.json, qui est le fichier que lit le pole
vision. Changer le nom ici suffit donc, a condition de regenerer derriere.

Seul le champ `nom` change. Les cotes `u` et `v` des compartiments sont la
geometrie du plateau et ne bougent pas.

Les noms doivent etre exactement les cles d'OBJETS_MED du depot thomas, sinon
la case retombe en cylindre de test sans rien dire.
"""
import pathlib
import re
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "config.py"

# case : (ancien nom, nouveau nom)
CHANGES = {
    4: ("pansement_compressif", "serum_phy"),
    6: ("aiguille_decomp",      "pansement_compressif"),
    7: ("pince_stylo",          "doliprane"),
}


def main():
    if not F.exists():
        sys.exit("config.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    deja = [k for k, (_, neuf) in CHANGES.items()
            if re.search(rf'^\s*{k}:\s*dict\(nom="{neuf}"', s, re.M)]
    if len(deja) == len(CHANGES):
        sys.exit("deja greffe, rien a faire")
    out = s
    for k, (vieux, neuf) in CHANGES.items():
        pat = rf'(^\s*{k}:\s*dict\()nom="{re.escape(vieux)}",\s*(u=)'
        if len(re.findall(pat, out, re.M)) != 1:
            sys.exit(f"case {k} : ancrage nom=\"{vieux}\" introuvable ou multiple")
        # on garde l'alignement de la colonne u= : le dict se relit a l'oeil
        champ = f'nom="{neuf}",'.ljust(28)
        out = re.sub(pat, rf'\g<1>{champ}\g<2>', out, count=1, flags=re.M)
    (ICI / "config.py.avant_cases").write_text(s)
    F.write_text(out)
    print("config.py greffe, sauvegarde dans config.py.avant_cases")
    for k, (vieux, neuf) in CHANGES.items():
        print(f"  case {k} : {vieux} -> {neuf}")
    print("\nregenerer, dans cet ordre :")
    print("  python3 build_scene.py")
    print("  PC_SIMU=$PWD python3 ~/thomas_src/thomas-main/objets/objets_medicaux.py")
    print("  python3 fiches_objets.py")


if __name__ == "__main__":
    main()

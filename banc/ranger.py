#!/usr/bin/env python3
"""Range le depot : ne laisse a la racine que ce qui sert, archive le reste.

    python3 ranger.py              liste ce qui serait deplace, ne touche a rien
    python3 ranger.py --faire      deplace

Rien n'est supprime. Tout part dans archive/, et git suit le deplacement comme
un renommage, donc l'historique est intact et un `git checkout` defait tout.

Pourquoi. Le depot porte 82 fichiers .py dont 9 seulement sont importes par le
runtime. Les 33 `patch_*.py` sont des traces de migration qui REECRIVENT le
code source : il suffit qu'un coequipier en lance un pour corrompre tars.py au
milieu d'une demo. Ils restent lisibles dans archive/ et dans l'historique.

La liste de ce qu'on garde est ci-dessous, en clair. Le script calcule ensuite
la fermeture transitive des imports locaux a partir de cette liste, donc un
fichier importe par un fichier garde est garde lui aussi, meme s'il n'est pas
cite. Impossible d'archiver par erreur une dependance.
"""
import argparse
import ast
import pathlib
import shutil
import sys

# Racines gardees. Tout ce qu'elles importent est garde par transitivite.
RUNTIME = ["config.py", "ik.py", "mains.py", "pilote_corps.py", "tars.py",
           "prendre.py", "vision.py", "api.py"]
GENERATION = ["build_scene.py", "fiches_objets.py", "sans_sangles.py",
              "make_harnais.py"]
OUTILS = ["marges.py", "voir_traj.py", "campagne.py", "sonde_g1d.py",
          "diag_fermeture.py", "diag_descente.py", "diag_harnais.py",
          "diag_portee.py", "ranger.py"]
GARDES = RUNTIME + GENERATION + OUTILS

ICI = pathlib.Path(__file__).resolve().parent
ARCHIVE = ICI / "archive"


def imports_locaux(p, connus):
    try:
        t = ast.parse(p.read_text())
    except Exception:
        return set()
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[0])
    return {m for m in out if m in connus}


def fermeture(racines, connus):
    """Tout ce que les racines importent, directement ou non."""
    vus, pile = set(), [r[:-3] for r in racines]
    while pile:
        m = pile.pop()
        if m in vus or m not in connus:
            continue
        vus.add(m)
        pile += list(imports_locaux(ICI / f"{m}.py", connus))
    return vus


def nettoie_gitignore(faire):
    """Enleve les lignes en double, garde la premiere et l'ordre."""
    f = ICI / ".gitignore"
    if not f.exists():
        return 0
    vues, out = set(), []
    for l in f.read_text().splitlines():
        c = l.strip()
        if c and not c.startswith("#"):
            if c in vues:
                continue
            vues.add(c)
        out.append(l)
    n = len(f.read_text().splitlines()) - len(out)
    if n and faire:
        f.write_text("\n".join(out) + "\n")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faire", action="store_true",
                    help="deplace vraiment ; sans lui le script ne fait que lister")
    a = ap.parse_args()

    connus = {p.stem for p in ICI.glob("*.py")}
    manquants = [g for g in GARDES if not (ICI / g).exists()]
    gardes = fermeture([g for g in GARDES if (ICI / g).exists()], connus)
    bouger = sorted(p for p in ICI.glob("*.py") if p.stem not in gardes)

    print(f"{len(connus)} fichiers .py a la racine")
    print(f"{len(gardes)} gardes : " + " ".join(sorted(gardes)))
    if manquants:
        print(f"pas encore la, ignores : {' '.join(manquants)}")
    print(f"\n{len(bouger)} a archiver :")
    for i in range(0, len(bouger), 5):
        print("  " + "  ".join(p.name for p in bouger[i:i + 5]))

    n = nettoie_gitignore(a.faire)
    if n:
        print(f"\n.gitignore : {n} lignes en double"
              + (" enlevees" if a.faire else " a enlever"))

    if not a.faire:
        print("\nrien n'a bouge. Relancer avec --faire pour appliquer.")
        return
    ARCHIVE.mkdir(exist_ok=True)
    (ARCHIVE / "LISEZMOI.md").write_text(
        "# Archive\n\n"
        "Scripts sortis de la racine par ranger.py. Rien n'est supprime, "
        "l'historique git les suit.\n\n"
        "Les `patch_*.py` sont des traces de migration : ils REECRIVENT le "
        "code source et ne doivent pas etre rejoues. Ils sont ici pour etre "
        "lus, pas lances.\n\n"
        "Le reste est de l'exploration ponctuelle, remplacee par les outils "
        "restes a la racine : marges.py, voir_traj.py, campagne.py et les "
        "diag_* de fermeture, descente, harnais et portee.\n")
    for p in bouger:
        shutil.move(str(p), str(ARCHIVE / p.name))
    print(f"\n{len(bouger)} fichiers deplaces dans archive/")
    print("verifier :  SCENE=scene_medicale.xml python3 -c 'import api'")


if __name__ == "__main__":
    main()

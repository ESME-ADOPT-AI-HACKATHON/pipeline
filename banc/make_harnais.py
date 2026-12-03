#!/usr/bin/env python3
"""Construit les scenes avec le harnais a sangles, depuis l'etat courant du depot.

    python3 make_harnais.py                    # les deux scenes, accroche nominale
    python3 make_harnais.py --x_av 0.150       # accroche avant reculee vers le ventre
    THOMAS=~/autre/chemin python3 make_harnais.py

Pour chaque scene donnee, ecrit a cote deux fichiers :

    g1_tars*_harnais.xml     le robot plus les deux plaques de sangle
    scene*_harnais.xml       la scene qui l'inclut

Aucun fichier existant n'est touche. Une fois ces fichiers ecrits, le harnais
s'allume au lancement de n'importe quel outil du banc :

    HARNAIS=1 SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique

Sans HARNAIS, rien ne change : le plateau est soude au torse, ce qui modelise
un plateau tenu par le bas, et aucune sangle n'encombre l'espace de travail.

Les plaques viennent de scene/sangles.py du depot thomas, charge par chemin et
non par sys.path : thomas/scene contient son propre config.py, qui masquerait
celui du banc.

La copie de PC-simu dans thomas/scene date du commit 4c5821b, trois commits
derriere main. On insere donc les sangles dans les fichiers COURANTS du banc,
pas dans ceux du depot thomas.

x_av est l'abscisse de l'accroche avant sur le bord exterieur du plateau, en
repere torse. 0.349 est le coin avant, valeur de sangles.py ; 0.051 le coin
arriere, ou le triangle degenere en une lame et ou la mesure ne veut plus rien
dire.
"""
import argparse
import importlib.util
import os
import pathlib
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--x_av", type=float, default=None,
                help="abscisse de l'accroche AVANT, repere torse, defaut 0.349")
ap.add_argument("--x_ar", type=float, default=None,
                help="abscisse de l'accroche ARRIERE, repere torse, defaut 0.051")
ap.add_argument("--y_ep", type=float, default=None,
                help="ecartement du point d'epaule, repere torse, defaut 0.07 ; "
                     "l'articulation d'epaule est a 0.100")
ap.add_argument("scenes", nargs="*",
                default=["scene_tars.xml", "scene_medicale.xml"])
a = ap.parse_args()

THOMAS = pathlib.Path(os.environ.get(
    "THOMAS", os.path.expanduser("~/thomas_src/thomas-main")))
f = THOMAS / "scene" / "sangles.py"
if not f.exists():
    sys.exit(f"{f} introuvable. Donner le depot thomas par THOMAS=...")
sp = importlib.util.spec_from_file_location("sangles_thomas", f)
SG = importlib.util.module_from_spec(sp)
sp.loader.exec_module(SG)

if a.y_ep is not None:
    SG.EPAULE = (SG.EPAULE[0], float(a.y_ep), SG.EPAULE[2])
if a.x_ar is not None:
    SG.X_AR = float(a.x_ar)
if a.x_av is not None:
    SG.X_AV = float(a.x_av)
if a.x_av is not None or a.x_ar is not None:
    if abs(SG.X_AV - SG.X_AR) < 0.02:
        print("  attention : accroche avant confondue avec l'arriere, le triangle "
              "degenere en lame et la mesure ne veut rien dire")

ICI = pathlib.Path.cwd()
A, B, C = SG.sommets("gauche")
print(f"  epaule A {[round(float(v), 3) for v in A]}"
      f"  avant B {[round(float(v), 3) for v in B]}"
      f"  arriere C {[round(float(v), 3) for v in C]}  (repere torse)")

fait = []
for nom in a.scenes:
    p = ICI / nom
    if not p.exists():
        print(f"  {nom} introuvable, ignore")
        continue
    txt = p.read_text()
    mo = re.search(r'<include file="(g1_[^"]+\.xml)"', txt)
    if mo is None:
        print(f"  {nom} : aucun <include file=\"g1_*.xml\">, ignore")
        continue
    base = mo.group(1)
    if not (ICI / base).exists():
        print(f"  {base} introuvable, {nom} ignore")
        continue
    bh = base[:-4] + "_harnais.xml"
    sh = nom[:-4] + "_harnais.xml"
    (ICI / bh).write_text(SG.inserer((ICI / base).read_text()))
    (ICI / sh).write_text(txt.replace(base, bh))
    print(f"  {sh} et {bh} ecrits")
    fait.append(sh)

if fait:
    print("\n  harnais allume :   HARNAIS=1 SCENE=scene_medicale.xml python3 voir_traj.py 8 --physique")
    print("  mesure du jeu  :   HARNAIS=1 SCENE=scene_medicale.xml python3 diag_harnais.py")
    print("  sans HARNAIS, le banc tourne comme avant, plateau tenu par le bas")

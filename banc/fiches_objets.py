#!/usr/bin/env python3
"""Fiches de prise des objets modelises, relevees sur la scene generee.

    python3 fiches_objets.py            ecrit fiches_objets.json
    THOMAS=~/autre/chemin python3 fiches_objets.py

Sans ce fichier, prendre.py planifie toutes les cases sur les cylindres de
test de build_scene.py : la pince vise 42 mm sur une seringue qui en fait 22.

Ce que ce script lit, et pourquoi il ne recalcule rien
------------------------------------------------------
objets_medicaux.py de l'equipe ecrit, dans chaque corps d'objet modelise, un
site {nom}_prise a la position de prise. Ce site est pose APRES le placement
automatique, donc il suit l'objet : les ciseaux tournes de 122.25 deg dans leur
case emportent leur point de prise avec eux. On lit donc la position reelle au
lieu de refaire le calcul et de risquer de diverger de son code.

Ce qui vient de son dictionnaire OBJETS_MED, parce que ce n'est pas dans le
XML : la largeur de prise et l'axe de fermeture.

L'angle des mors est deduit, pas repris de la case. Pour les cylindres de test
il est impose par la case, le petit cote prenant l'epaisseur des mors. Pour un
objet reel c'est l'objet qui l'impose : on serre une seringue en travers de son
corps, pas dans le sens de sa longueur. L'axe de fermeture est donne dans le
repere de l'objet, on le tourne par l'orientation du corps dans la scene.

Le releve du TCP, et pourquoi dzg n'est pas nul
------------------------------------------------
Les mors descendent 33 mm sous le TCP. Les quatre objets modelises sont plats
et se prennent entre 6 et 16 mm au-dessus du fond de leur case : amener le TCP
a la hauteur de prise enfoncerait les mors de 20 a 27 mm dans le plateau.

Mais les mors font 66 mm de long. Il suffit de remonter le TCP pour que leur
bout rase le fond, et de saisir avec leur partie basse. C'est ce que dzg
exprime : plan_prise fait pg = pos + [0, 0, dzg]. La profondeur du bout des
mors est mesuree sur le modele, pas ecrite en dur, pour qu'un changement de
pince la suive.

Sorties, par objet, dans fiches_objets.json :
    diam      largeur de prise, en metres
    angle     angle des mors en degres, 0 = ouverture selon y, 90 = selon x
    pos       point de prise en repere monde, a la keyframe
    dzg       remontee du TCP au-dessus du point de prise
    demi_h    hauteur du TCP au-dessus du fond de la case, dzg compris
    serrage   surplus de fermeture, pour les objets mous

L'ouverture de la pince pendant la descente n'est PAS ici : elle depend de la
case visee et de la vraie forme de l'objet, elle est calculee par
prendre.ouverture_dispo() et mesuree par marges.py.
"""
import json
import math
import os
import pathlib
import sys

import mujoco
import numpy as np

import config as C

ICI = pathlib.Path.cwd()
THOMAS = pathlib.Path(os.environ.get(
    "THOMAS", os.path.expanduser("~/thomas_src/thomas-main")))
SCENE = os.environ.get("SCENE_MED", "scene_medicale.xml")
CREUX = 0.010      # enfoncement de l'objet dans sa case, cf. prendre.CREUX
GARDE = 0.002      # hauteur laissee entre le bout des mors et le fond

# Axe de fermeture dans le repere de l'objet. "y_objet" est le meme axe que
# "y", le suffixe de son code ne fait que rappeler que l'objet est tourne.
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "y_objet": (0.0, 1.0, 0.0)}


def charger_objets_med():
    """OBJETS_MED du depot thomas. Rien n'est execute a l'import, build() est
    sous __main__."""
    d = THOMAS / "objets"
    if not (d / "objets_medicaux.py").exists():
        sys.exit(f"{d}/objets_medicaux.py introuvable. Donner le depot thomas "
                 f"par THOMAS=... (actuel : {THOMAS})")
    sys.path.insert(0, str(d))
    import objets_medicaux
    return objets_medicaux.OBJETS_MED


def profondeur_mors(m, d, side="right"):
    """Distance du TCP au bout des mors, le long de l'axe x du site.

    Mesuree sur les coins des geoms de mors dans le repere du site, donc
    valable quelle que soit la pince montee. En prise par le dessus, ik.repere_
    dessus met cet axe vers le bas : c'est de combien les mors plongent sous le
    point vise.
    """
    import itertools
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")
    R, p = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    bas = 0.0
    for b in (f"{side}_dex1_finger_link_1", f"{side}_dex1_finger_link_2"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_contype[g] == 0:
                continue
            c, Rg, hs = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            for sg in itertools.product((-1, 1), repeat=3):
                coin = c + Rg @ (np.array(sg) * hs)
                bas = max(bas, float((R.T @ (coin - p))[0]))
    return bas


def main():
    if not (ICI / SCENE).exists():
        sys.exit(f"{SCENE} introuvable. Lancer d'abord, dans cet ordre :\n"
                 f"  python3 build_scene.py\n"
                 f"  PC_SIMU=$PWD python3 {THOMAS}/objets/objets_medicaux.py")
    med = charger_objets_med()
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    case_de = {C.CASES[k]["nom"]: k for k in C.CASES}

    mors = profondeur_mors(m, d)
    print(f"bout des mors a {mors*1000:.1f} mm sous le TCP, garde de "
          f"{GARDE*1000:.0f} mm au fond\n")
    out = {}
    print(f"{'objet':22}{'diam_mm':>9}{'angle':>7}{'h_prise':>9}{'dzg_mm':>8}")
    for nom, obj in med.items():
        k = case_de.get(nom)
        s, b = sid(f"{nom}_prise"), bid(nom)
        if k is None or s < 0 or b < 0:
            print(f"  {nom} ignore : case {k}, site {s}, corps {b}")
            continue
        p = d.site_xpos[s].copy()
        R = d.xmat[b].reshape(3, 3)
        pr = obj["prise"]
        axe = AXES.get(pr["axe_fermeture"])
        if axe is None:
            sys.exit(f"axe de fermeture inconnu pour {nom} : {pr['axe_fermeture']}")
        u = R @ np.array(axe)
        # plan_prise construit u = [sin(a), cos(a), 0] : a = 0 ouvre selon y.
        ang = math.degrees(math.atan2(u[0], u[1])) % 180.0
        fond = float(d.site_xpos[sid(f"comp_{k}")][2]) - CREUX
        # Un objet mou deja pince ne doit pas etre serre davantage. On ne peut
        # pas ecrire 0 : plan_prise fait `pr.get("serrage") or PRISE["serrage"]`,
        # et 0 retombe sur la valeur globale. 1e-9 vaut zero sans declencher ce
        # repli.
        ser = pr.get("serrage_max")
        ser = 1e-9 if ser == 0.0 else (None if ser is None else float(ser))
        centre = d.site_xpos[sid(f"comp_{k}")][:2]
        h = float(p[2]) - fond
        # Remontee du TCP pour que le bout des mors rase le fond au lieu de le
        # traverser. Nulle si l'objet est assez haut.
        dzg = max(0.0, mors + GARDE - h)
        # Encombrement des mors ouverts dans la case : epaisseur sur
        # (ouverture + hors-tout). L'angle decide lequel prend quelle cote.
        W, D = C.CASES[k]["u"][1] - C.CASES[k]["u"][0], \
               C.CASES[k]["v"][1] - C.CASES[k]["v"][0]
        Q = C.PINCE
        out[nom] = dict(case=k, diam=round(float(pr["largeur"]), 5),
                        angle=round(ang, 2),
                        pos=[round(float(v), 5) for v in p],
                        dzg=round(dzg, 5),
                        demi_h=round(h + dzg, 5),
                        serrage=ser, note=pr.get("note", ""))
        print(f"  {nom:20}{pr['largeur']*1000:9.1f}{ang:7.1f}{h*1000:9.1f}"
              f"{dzg*1000:8.1f}")
        if pr.get("note"):
            print(f"      {pr['note']}")

    (ICI / "fiches_objets.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nfiches_objets.json ecrit, {len(out)} objets. "
          "Les autres cases gardent leur cylindre de test.")
    print("Jeu des mors dans chaque case : python3 marges.py")


if __name__ == "__main__":
    main()

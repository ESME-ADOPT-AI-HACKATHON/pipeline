#!/usr/bin/env python3
"""Sort les sangles de la scene generee, et en garde une copie avec.

    python3 sans_sangles.py                       # g1_tars_medical.xml
    python3 sans_sangles.py g1_tars_medical.xml

Depuis le push du harnais, objets_medicaux.py appelle sangles.inserer() sans
condition : toute scene regeneree contient les deux plaques, donc le banc
mesure contre un harnais qu'on a decide d'abandonner au profit d'un plateau
tenu par le bas, et make_harnais.py en insererait une seconde paire.

Ce script remet les choses dans l'ordre apres chaque regeneration :

    g1_tars_medical_harnais.xml   la version generee, telle quelle, AVEC
    scene_medicale_harnais.xml    la scene qui l'inclut, pour HARNAIS=1
    g1_tars_medical.xml           reecrite SANS, c'est la scene par defaut

Il enleve exactement ce que sangles.inserer ecrit : le commentaire reperage,
les deux maillages, les deux corps, et les exclusions de contact.

A terme c'est dans objets_medicaux.py que ca se regle, par un
    if os.environ.get("SANGLES", "1") not in ("", "0"):
        g = sangles.inserer(g)
qui rendrait ce script inutile. En attendant, le relancer apres chaque
regeneration.
"""
import pathlib
import re
import sys

MOTIFS = (
    r'[ \t]*<!-- sangles : scene/sangles\.py -->\n',
    r'[ \t]*<mesh name="sangle_\w+"[^/]*/>\n',
    r'[ \t]*<body name="sangle_\w+">\n(?:.*?\n)*?[ \t]*</body>\n',
    r'[ \t]*<exclude body1="sangle_\w+"[^/]*/>\n',
)


def strip(xml):
    for m in MOTIFS:
        xml = re.sub(m, "", xml)
    # <contact> devenu vide : on le laisse, MuJoCo l'accepte et d'autres
    # exclusions peuvent y arriver plus tard.
    return xml


def main():
    base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "g1_tars_medical.xml")
    if not base.exists():
        sys.exit(f"{base} introuvable : regenerer d'abord la scene")
    txt = base.read_text()
    if "sangle" not in txt:
        print(f"{base} ne contient pas de sangle, rien a faire")
        return
    bh = base.with_name(base.stem + "_harnais.xml")
    bh.write_text(txt)
    nu = strip(txt)
    if "sangle" in nu:
        sys.exit("des mentions de sangle subsistent : les motifs de "
                 "sans_sangles.py ne collent plus a sangles.inserer, "
                 "verifier scene/sangles.py du depot thomas")
    base.write_text(nu)
    print(f"{bh.name} ecrit, avec les sangles")
    print(f"{base.name} reecrit, sans")

    # scene qui inclut cette base
    for s in sorted(pathlib.Path.cwd().glob("scene_*.xml")):
        if "_harnais" in s.name:
            continue
        t = s.read_text()
        if f'file="{base.name}"' in t:
            sh = s.with_name(s.stem + "_harnais.xml")
            sh.write_text(t.replace(base.name, bh.name))
            print(f"{sh.name} ecrit")

    try:
        import mujoco
        for s in sorted(pathlib.Path.cwd().glob("scene_medicale*.xml")):
            m = mujoco.MjModel.from_xml_path(str(s))
            ns = sum(1 for g in range(m.ngeom)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or
                         "").startswith("sangle"))
            print(f"  {s.name:32} compile, {m.ngeom} geoms dont {ns} de sangle")
    except Exception as e:
        print(f"  verification de compilation impossible : {e}")


if __name__ == "__main__":
    main()

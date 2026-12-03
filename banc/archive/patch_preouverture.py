#!/usr/bin/env python3
"""Pre-ouverture de la pince calculee par objet, au lieu de diametre + 12 mm.

    python3 patch_preouverture.py
    python3 fiches_objets.py        # a relancer : ecrit ouv_pre

Mesure dans le viewer sur la seringue : le TCP s'arrete 27.3 mm au-dessus du
point vise, et le seul contact du bras est le patin du mors 2 pose sur plat_d,
le bord droit du plateau. executer pre-ouvre a diametre + 12 mm, soit 34 mm,
plus deux patins de 15.1 mm : 64 mm d'encombrement dans une case de 58.

fiches_objets.py calcule maintenant ouv_pre, la plus grande ouverture qui tient
dans la case avec 1 mm de garde contre chaque paroi. Cette patch la fait
transiter de la fiche jusqu'a la pince :

    prendre.Prise      champ ouv_pre, 0 = comportement d'avant
    prises_du_banc     le lit dans fiches_objets.json
    tars._plan_une     le recopie dans le plan
    tars.executer      pre-ouvre a ouv_pre s'il est fourni
    voir_traj.py       meme calcul, sinon l'arret sur la fermeture se declenche
                       au mauvais moment

Les cylindres de test n'ont pas de fiche et gardent diametre + 12 mm.

Sauvegardes en .avant_preouv.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()

VIEUX_PRE = 'serrer_a(min(0.094, pl.get("diam", 0.03) + 0.012))'
NEUF_PRE = ('serrer_a(min(0.094, pl.get("ouv_pre")\n'
            '                                  or pl.get("diam", 0.03) + 0.012))')

EDITS = {
    "prendre.py": [
        ('''    angle: float = 0.0          # angle des mors en degres, impose par la case''',
         '''    angle: float = 0.0          # angle des mors en degres, impose par la case
    ouv_pre: float = 0.0        # ouverture pendant la descente, m, 0 = diam+12mm'''),
        ('''                           dzg=fi["dzg"], angle=fi["angle"],
                           serrage=fi["serrage"] or 0.0)''',
         '''                           dzg=fi["dzg"], angle=fi["angle"],
                           serrage=fi["serrage"] or 0.0,
                           ouv_pre=fi.get("ouv_pre") or 0.0)'''),
    ],
    "tars.py": [
        ('''                diam=pr["diam"],''',
         '''                diam=pr["diam"], ouv_pre=pr.get("ouv_pre", 0.0),'''),
        ("    x_pre = MAINS[side]." + VIEUX_PRE + "[0]",
         "    # ouv_pre : ouverture qui tient dans la case, ecrite par\n"
         "    # fiches_objets.py. A defaut, diametre + 12 mm comme avant.\n"
         "    x_pre = MAINS[side]." + NEUF_PRE.replace("\n                                  ",
                                                      "\n                                         ") + "[0]"),
    ],
    "voir_traj.py": [
        ("    x_pre = h." + VIEUX_PRE + "[0]",
         "    x_pre = h." + NEUF_PRE.replace("\n                                  ",
                                           "\n                             ") + "[0]"),
    ],
}


def main():
    for nom in EDITS:
        if not (ICI / nom).exists():
            sys.exit(f"{nom} introuvable : lancer depuis le dossier mujoco")
    if "ouv_pre" in (ICI / "tars.py").read_text():
        sys.exit("deja greffe, rien a faire")
    sorties = []
    for nom, edits in EDITS.items():
        s = (ICI / nom).read_text()
        for vieux, neuf in edits:
            if s.count(vieux) != 1:
                sys.exit(f"{nom} : ancrage trouve {s.count(vieux)} fois au lieu "
                         f"d'une :\n{vieux[:70]}\npatch_fiches.py a-t-il ete passe ?")
            s = s.replace(vieux, neuf, 1)
        sorties.append((nom, s))
    for nom, s in sorties:
        (ICI / (nom + ".avant_preouv")).write_text((ICI / nom).read_text())
        (ICI / nom).write_text(s)
    print("greffe. Relancer maintenant :  python3 fiches_objets.py")


if __name__ == "__main__":
    main()

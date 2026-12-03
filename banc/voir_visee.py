"""Voir a l'oeil pourquoi viser l'objet peut faire rater la prise.

Joue la saisie de la seringue en decalant le point vise, objet laisse a sa
place. Mesure du 3 decembre : la prise tient a +-1 mm en travers, rate a
2 mm. Hypothese a confirmer a l'image : un mors se pose sur le rebord de la
case, la pince ne descend plus et se ferme dans le vide.

    SCENE=scene_medicale.xml python3 voir_visee.py 0       visee nominale
    SCENE=scene_medicale.xml python3 voir_visee.py 2       2 mm en travers
    SCENE=scene_medicale.xml python3 voir_visee.py 15 x    15 mm en long

A lancer dans un terminal sur l'ecran de la machine, pas en ssh.
"""
import sys

import numpy as np

import prendre as P

mm = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
axe = sys.argv[2] if len(sys.argv) > 2 else "y"
case, nom = 1, "seringue"
p0 = np.array(P.pose_case(case, P.PRISES[nom]), dtype=float)
d = np.array([mm / 1000.0, 0.0, 0.0]) if axe == "x" else np.array([0.0, mm / 1000.0, 0.0])
print(f"seringue, visee decalee de {mm:+g} mm {'en long' if axe == 'x' else 'en travers'}")
r = P.prendre(case, P.PRISES[nom], vue=True, objet=nom, pos=p0 + d)
print(f"etat {r.get('etat')}, tenu {bool(r.get('pts_tendu', 0))}, "
      f"levee {round(r.get('levee_mm') or 0.0, 1)} mm")

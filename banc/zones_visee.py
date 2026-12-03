"""Zone ou la pince peut viser dans chaque case sans toucher les rebords.

Mesure du 3 decembre sur la seringue : la visee tolere +-1 mm dans le sens
d'ouverture des mors, et +-15 mm dans le sens des mors. Les mors passent a
un millimetre et demi des rebords d'une case de 58 mm ; un decalage de
2 mm en pose un sur la paroi, la pince ne descend plus et se ferme dans le
vide. Viser le centre de l'objet n'est donc possible que dans cette zone.

Pour chaque objet, a sa place et a l'angle nominal, on decale le point vise
le long de u (ouverture des mors) puis de v (le long des mors), et on garde
la plage continue qui saisit. Resultat dans zones_visee.json, lu par
jumeau.py pour borner la visee.

    SCENE=scene_medicale.xml python3 zones_visee.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

import jumeau as J
import prendre as P

PAS_U, ETENDUE_U = 1.0, 6.0      # mm, sens d'ouverture : le sens serre
PAS_V, ETENDUE_V = 5.0, 25.0     # mm, le long des mors : le sens libre
SORTIE = pathlib.Path(__file__).resolve().parent / "zones_visee.json"


def axes(a_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """u : direction d'ouverture, convention tars.py ; v : le long des mors."""
    a = math.radians(a_deg)
    u = np.array([math.sin(a), math.cos(a), 0.0])
    v = np.array([math.cos(a), -math.sin(a), 0.0])
    return u, v


def plage(nom: str, p0: np.ndarray, d: np.ndarray, pas: float, etendue: float) -> tuple[float, float, dict]:
    ok: dict[float, bool] = {}
    k = -etendue
    while k <= etendue + 1e-9:
        r = P.prendre(J.geometrie(nom)["case"], P.PRISES[nom], objet=nom, pos=p0 + d * k / 1000.0)
        ok[round(k, 3)] = bool(r.get("pts_tendu", 0))
        k += pas
    if not ok.get(0.0, False):
        return 0.0, 0.0, ok
    bas = 0.0
    while ok.get(round(bas - pas, 3), False):
        bas -= pas
    haut = 0.0
    while ok.get(round(haut + pas, 3), False):
        haut += pas
    return bas, haut, ok


def main() -> int:
    noms = sys.argv[1:] or ["seringue", "pansement_thoracique", "ciseaux",
                            "doliprane", "serum_phy", "rouleau"]
    res = json.loads(SORTIE.read_text(encoding="utf-8")) if SORTIE.exists() else {}
    for nom in noms:
        g = J.geometrie(nom)
        a = g["mors_nominal"]
        u, v = axes(a)
        p0 = g["prise_nominale"]
        ub, uh, _ = plage(nom, p0, u, PAS_U, ETENDUE_U)
        vb, vh, _ = plage(nom, p0, v, PAS_V, ETENDUE_V)
        res[nom] = dict(mors=a, u=[ub, uh], v=[vb, vh],
                        u_borne=[ub <= -ETENDUE_U, uh >= ETENDUE_U],
                        v_borne=[vb <= -ETENDUE_V, vh >= ETENDUE_V])
        print(f"{nom:22} ouverture [{ub:+.0f}, {uh:+.0f}] mm   le long [{vb:+.0f}, {vh:+.0f}] mm",
              flush=True)
        SORTIE.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

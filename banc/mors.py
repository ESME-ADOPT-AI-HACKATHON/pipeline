"""La regle d'angle des mors, sans MuJoCo, partagee par le jumeau et la
fenetre de controle. Une seule definition : ce que la fenetre dessine est
exactement ce que le bras fera.

Convention de tars.py : u = [sin a, cos a] est la direction d'ouverture,
donc a = 0 ouvre selon y et a = 90 selon x, et la direction d'ouverture fait
(90 - a) degres avec x. Les mors s'ouvrent en travers de l'axe long psi de
l'objet, d'ou a = -psi. La pince etant symetrique par demi-tour, tout se
compare modulo 180.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

ICI: pathlib.Path = pathlib.Path(__file__).resolve().parent
MARGE_FENETRE: float = 2.5   # degres rentres dans la fenetre mesuree
_CACHE: dict[str, Any] = {}


def pliage(a: float, demi: float = 90.0) -> float:
    """Angle ramene dans [-demi, demi)."""
    return (a + demi) % (2.0 * demi) - demi


def _json(nom: str) -> dict[str, Any]:
    if nom not in _CACHE:
        f = ICI / nom
        _CACHE[nom] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return _CACHE[nom]


def fenetre(objet: str) -> dict[str, Any] | None:
    """Fenetre mesuree par fenetres_mors.py, ou None."""
    return _json("fenetres_mors.json").get(objet)


def geometrie(objet: str) -> dict[str, Any] | None:
    """Axe long, isotropie et angle nominal, exportes par fenetres_mors.py."""
    return _json("geometries.json").get(objet)


def borner(objet: str, voulu: float) -> tuple[float, bool]:
    """Ramene un angle de mors dans ce que la case laisse passer."""
    f = fenetre(objet)
    if f is None:
        return pliage(voulu), False
    nominal = float(f["nominal"])
    bas = float(f["bas"]) + (MARGE_FENETRE if float(f["bas"]) < 0 else 0.0)
    haut = float(f["haut"]) - (MARGE_FENETRE if float(f["haut"]) > 0 else 0.0)
    rel = pliage(voulu - nominal)
    rel_b = min(max(rel, bas), haut)
    return pliage(nominal + rel_b), abs(rel_b - rel) > 1e-6


def perpendiculaire(psi: float) -> float:
    """Angle de mors qui ouvre la pince a 90 degres de l'axe psi."""
    return pliage(-psi)


def mors_pour(objet: str, psi_vu: float | None) -> tuple[float, float, bool]:
    """(angle applique, angle voulu, borne par la case) pour un objet vu.

    Objet isotrope, ou sans axe vu : l'angle nominal, celui de la case.
    """
    g = geometrie(objet)
    if g is None:
        return 0.0, 0.0, False
    if g["isotrope"] or psi_vu is None:
        return float(g["mors_nominal"]), float(g["mors_nominal"]), False
    voulu = perpendiculaire(psi_vu)
    a, b = borner(objet, voulu)
    return a, voulu, b


def ouverture(a: float) -> tuple[float, float]:
    """Direction d'ouverture des mors dans le plan du plateau."""
    r = math.radians(a)
    return math.sin(r), math.cos(r)


# ---- ou viser ---------------------------------------------------------------

MARGE_U_MM: float = 0.5   # sens d'ouverture : la zone y fait parfois +-1 mm
MARGE_V_MM: float = 2.5   # le long des mors : la zone y fait des centimetres


def zone(objet: str) -> dict[str, Any] | None:
    """Zone de visee mesuree par zones_visee.py, ou None."""
    return _json("zones_visee.json").get(objet)


def _borne(x: float, lo: float, hi: float, marge: float) -> float:
    lo2 = lo + marge if lo < 0 else lo
    hi2 = hi - marge if hi > 0 else hi
    if lo2 > hi2:
        lo2 = hi2 = 0.5 * (lo2 + hi2)
    return min(max(x, lo2), hi2)


def borner_visee(objet: str, nominal_xy: Any, cible_xy: Any) -> tuple[tuple[float, float], bool, float, float]:
    """Ramene le point vise dans la zone que la case autorise.

    On decompose l'ecart entre la cible et le point nominal selon u, sens
    d'ouverture des mors, et v, le long des mors, a l'angle nominal ou la
    zone a ete mesuree, et on borne chaque composante. Dans le sens u, ou
    la zone est etroite, la pince reste presque centree : c'est la
    pre-ouverture qui rattrape le decalage de l'objet. Dans le sens v, elle
    suit l'objet.

    Rend (point vise, borne ou non, ecart u retenu en mm, ecart v en mm).
    """
    z = zone(objet)
    nx, ny = float(nominal_xy[0]), float(nominal_xy[1])
    cx, cy = float(cible_xy[0]), float(cible_xy[1])
    if z is None:
        # Zone pas encore mesuree : on ne suit pas l'objet. Viser sans
        # borne fait rater la seringue des 2 mm de decalage, et rien ne dit
        # que les autres objets ont plus de marge.
        return (nx, ny), (abs(cx - nx) + abs(cy - ny)) > 1e-9, 0.0, 0.0
    r = math.radians(float(z["mors"]))
    ux, uy = math.sin(r), math.cos(r)
    vx, vy = math.cos(r), -math.sin(r)
    du = 1000.0 * ((cx - nx) * ux + (cy - ny) * uy)
    dv = 1000.0 * ((cx - nx) * vx + (cy - ny) * vy)
    du_b = _borne(du, float(z["u"][0]), float(z["u"][1]), MARGE_U_MM)
    dv_b = _borne(dv, float(z["v"][0]), float(z["v"][1]), MARGE_V_MM)
    x = nx + (du_b * ux + dv_b * vx) / 1000.0
    y = ny + (du_b * uy + dv_b * vy) / 1000.0
    return (x, y), (abs(du_b - du) > 1e-6 or abs(dv_b - dv) > 1e-6), du_b, dv_b

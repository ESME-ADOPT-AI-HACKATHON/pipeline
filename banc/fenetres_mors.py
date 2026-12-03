"""Fenetre d'angles de mors que chaque case laisse passer, mesuree.

Une pince parallele tournee dans une case etroite accroche les rebords
pendant la descente, s'arrete au-dessus de l'objet et se ferme dans le
vide. Mesure du 3 decembre sur la seringue : seuls les mors a moins de
5 degres de l'angle de la case la saisissent, quelle que soit la rotation
de la seringue elle-meme. Viser perpendiculairement a l'objet n'est donc
possible qu'a l'interieur de cette fenetre.

Ce script la mesure pour chaque objet allonge : objet a sa pose nominale,
on balaie l'angle des mors autour de l'angle nominal et on garde la plage
continue qui saisit. Le resultat va dans fenetres_mors.json, que jumeau.py
lit pour borner l'angle perpendiculaire.

A relancer si le plateau, les objets ou la pince changent :

    SCENE=scene_medicale.xml python3 fenetres_mors.py
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys

import jumeau as J
import prendre as P

PAS: float = 5.0
ETENDUE: float = 45.0
SORTIE: pathlib.Path = pathlib.Path(__file__).resolve().parent / "fenetres_mors.json"


def mesurer(nom: str) -> dict:
    g = J.geometrie(nom)
    nominal = g["mors_nominal"]
    ok: dict[float, bool] = {}
    k = -ETENDUE
    while k <= ETENDUE + 1e-9:
        pr = dataclasses.replace(P.PRISES[nom], angle=float(nominal + k))
        r = P.prendre(g["case"], pr, objet=nom)
        ok[k] = bool(r.get("pts_tendu", 0))
        print(f"   {nom:22} mors {nominal + k:+7.1f}  ({k:+5.1f})  "
              f"{'saisit' if ok[k] else '-'}", flush=True)
        k += PAS
    if not ok.get(0.0, False):
        return dict(nominal=nominal, bas=0.0, haut=0.0, mesure="nominal_echoue")
    bas = 0.0
    while ok.get(bas - PAS, False):
        bas -= PAS
    haut = 0.0
    while ok.get(haut + PAS, False):
        haut += PAS
    return dict(nominal=nominal, bas=bas, haut=haut,
                borne_bas=bas <= -ETENDUE, borne_haut=haut >= ETENDUE)


def main() -> int:
    J.exporter_geometries()
    print("geometries.json ecrit", flush=True)
    noms = [n for n in sys.argv[1:]] or [
        n for n in ("seringue", "gaz", "pansement_thoracique", "ciseaux")]
    res: dict[str, dict] = {}
    if SORTIE.exists():
        res = json.loads(SORTIE.read_text(encoding="utf-8"))
    for nom in noms:
        if J.geometrie(nom)["isotrope"]:
            print(f"{nom} : isotrope, angle sans effet, rien a mesurer", flush=True)
            continue
        res[nom] = mesurer(nom)
        f = res[nom]
        print(f"{nom} : fenetre [{f['nominal'] + f['bas']:+.1f}, {f['nominal'] + f['haut']:+.1f}] "
              f"autour de {f['nominal']:+.1f}", flush=True)
        SORTIE.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

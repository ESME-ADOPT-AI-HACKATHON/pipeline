"""Le jumeau tient-il ses promesses ? Mesure, objet par objet.

Pour chaque objet on tire des poses perturbees autour de sa pose nominale :
un decalage dans un disque et, pour les objets allonges, une rotation. A
chaque pose, l'objet de la scene y est place, puis on compare deux saisies :

  centre de case  l'ancien comportement : la pince vise le centre de la
                  case avec l'angle nominal, comme si l'objet n'avait pas
                  bouge. C'est ce qui arriverait sur le vrai robot.
  pose vue        le jumeau : la pose passe par toute la chaine, pixels,
                  homographie, axe plie a 180 degres, puis la pince vise le
                  centre de l'objet, mors perpendiculaires a son axe.

Les poses qui font traverser une paroi sont ecartees et comptees a part :
elles ne sont pas realisables, ni en vrai ni en simulation.

    SCENE=scene_medicale.xml python3 campagne_jumeau.py
    SCENE=scene_medicale.xml python3 campagne_jumeau.py --n 10 --mm 15 --deg 25
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np

import jumeau as J
import plan_image as PI
import prendre as P

# Une camera plausible : les quatre coins cliques chez limace le 3 decembre.
COINS_PX = np.array([[82.0, 122.0], [557.0, 130.0], [630.0, 430.0], [8.0, 404.0]])


def detection(H: np.ndarray, centre_monde: np.ndarray, psi: float) -> tuple[float, float, float]:
    """Ce que la vision rendrait pour un objet a cette pose : centre en pixels
    et axe en degres, anti-horaire, y vers le haut, plie dans [-90, 90)."""
    dx, dy = J.decalage_plateau()
    Hi = np.linalg.inv(H)

    def px(xm: float, ym: float) -> np.ndarray:
        v = Hi @ np.array([xm, ym, 1.0])
        return v[:2] / v[2]

    c = np.array([centre_monde[0] - dx, centre_monde[1] - dy])
    a = math.radians(psi)
    u = np.array([math.cos(a), math.sin(a)]) * 0.02
    p1, p2, pc = px(*(c - u)), px(*(c + u)), px(*c)
    ang = math.degrees(math.atan2(-(p2[1] - p1[1]), p2[0] - p1[0]))
    return float(pc[0]), float(pc[1]), J._pliage(ang)


def decoder(H: np.ndarray, x: float, y: float, ang: float) -> tuple[np.ndarray, float]:
    """Le chemin inverse, celui de la centrale : pixels -> monde, axe plateau."""
    xp, yp = PI.point(H, x, y)
    dx, dy = J.decalage_plateau()
    return np.array([xp + dx, yp + dy]), J._pliage(PI.lacet(H, x, y, ang))


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=6, help="poses par objet")
    a.add_argument("--mm", type=float, default=12.0, help="rayon du decalage, mm")
    a.add_argument("--deg", type=float, default=25.0, help="rotation max, degres")
    a.add_argument("--objets", default="seringue,gaz,pansement_thoracique,ciseaux,"
                                       "doliprane,serum_phy,rouleau")
    a.add_argument("--graine", type=int, default=20261203)
    o = a.parse_args()

    H = PI.calculer(COINS_PX)
    rng = np.random.default_rng(o.graine)
    print(f"poses : decalage <= {o.mm:g} mm, rotation <= {o.deg:g} deg, {o.n} par objet\n")
    print(f"{'':34}{'centre':>9}{'zone':>11}{'zone':>11}")
    print(f"{'objet':22}{'poses':>6}{'murs':>6}{'de case':>9}{'+ mors case':>12}"
          f"{'+ perpend.':>11}")
    total = {"nominal": 0, "jumeau": 0, "case": 0, "n": 0}
    for nom in o.objets.split(","):
        g = J.geometrie(nom)
        ok_nom = ok_jum = ok_case = valides = murs = 0
        err_pos: list[float] = []
        err_ang: list[float] = []
        essais = 0
        while valides < o.n and essais < 6 * o.n:
            essais += 1
            r = o.mm / 1000.0 * math.sqrt(rng.uniform())
            t = rng.uniform(0.0, 2.0 * math.pi)
            vrai_c = g["centre"] + r * np.array([math.cos(t), math.sin(t)])
            dpsi = 0.0 if g["isotrope"] else rng.uniform(-o.deg, o.deg)
            vrai_psi = J._pliage(g["psi"] + dpsi)
            # Pose realisable ? Sinon elle ne l'est pas non plus en vrai.
            pl = J.placer(nom, vrai_c, vrai_psi)
            J.restaurer(nom, pl["q0"])
            if pl["recale_mm"] > 0.5 or pl["rotation_reduite"]:
                murs += 1
                continue
            valides += 1
            # Ancien comportement, objet deplace
            pl = J.placer(nom, vrai_c, vrai_psi)
            try:
                b = P.prendre(g["case"], P.PRISES[nom], objet=nom)
                ok_nom += bool(b.get("pts_tendu", 0))
            finally:
                J.restaurer(nom, pl["q0"])
            # Jumeau, par toute la chaine de la vision
            x, y, ang = detection(H, vrai_c, vrai_psi)
            c_vu, psi_vu = decoder(H, x, y, ang)
            err_pos.append(1000.0 * float(np.linalg.norm(c_vu - vrai_c)))
            if not g["isotrope"]:
                err_ang.append(abs(J._pliage(psi_vu - vrai_psi)))
            rj = J.saisir_pose(nom, c_vu, psi_vu, regle="perpendiculaire", visee="zone")
            ok_jum += bool(rj["tenu"])
            rc = J.saisir_pose(nom, c_vu, psi_vu, regle="case", visee="zone")
            ok_case += bool(rc["tenu"])
        n = max(valides, 1)
        total["nominal"] += ok_nom
        total["jumeau"] += ok_jum
        total["case"] += ok_case
        total["n"] += valides
        print(f"{nom:22}{valides:>6}{murs:>6}{100*ok_nom/n:8.0f} %{100*ok_case/n:10.0f} %"
              f"{100*ok_jum/n:10.0f} %", flush=True)
    n = max(total["n"], 1)
    print(f"\n{'ensemble':22}{total['n']:>6}{'':>6}{100*total['nominal']/n:8.0f} %"
          f"{100*total['case']/n:10.0f} %{100*total['jumeau']/n:10.0f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())

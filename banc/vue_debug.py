"""Fenetre de controle : ce que la camera voit, et la case qui en sort.

A lancer dans un second terminal, a cote de la centrale. Ce programme ne
touche ni au robot ni a MuJoCo : il refait seulement, en direct et sur
l'image, le raisonnement que la centrale fait a l'aveugle.

Pour chaque objet detecte il affiche la boite, la classe YOLO et sa
confiance, le nom du banc correspondant, et surtout LA CASE qui serait
choisie. C'est ce qu'il faut voir quand le bras se trompe de case : soit
YOLO s'est trompe d'objet, soit l'homographie envoie le centre de la boite
dans la mauvaise case, et les deux ne se corrigent pas au meme endroit.

Le contour du plateau simule est dessine par-dessus, avec ses 9 cases et
une fleche vers l'avant, pour voir ou tombe la calibration.

    python3 vue_debug.py --vision ~/visual-recognition --source 2

Touches : c pour recaler les 4 coins du plateau SUR L'IMAGE EN DIRECT, la
grille se redessinant aussitot ; q ou Echap pour quitter ; s pour
enregistrer l'image affichee.

La calibration se fait donc ici, en voyant le resultat, et plus a l'aveugle
dans plan_image.py : on clique, on regarde si la grille couvre la planche,
on recommence si besoin.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

import mors as _mors
import plan_image as _plan

# Doit rester d'accord avec YOLO_VERS_BANC de centrale.py. Duplique ici
# volontairement : importer centrale chargerait MuJoCo et un second robot
# pour une fenetre qui ne fait que dessiner.
YOLO_VERS_BANC: dict[str, str] = {
    "syringe": "seringue",
    "scissors": "ciseaux",
    "paracetamol": "doliprane",
    "saline_solution": "serum_phy",
    "bandage": "gaz",
    "surgical_tape": "pansement_thoracique",
    "adhesive_refill": "rouleau",
}
VERT = (90, 240, 140)
JAUNE = (0, 230, 255)
ROUGE = (0, 0, 255)
GRIS = (150, 150, 150)


ORANGE = (0, 140, 255)


def dessiner_pince(cv2: Any, vis: Any, H: np.ndarray, x: float, y: float,
                   nom: str, angle_img: float | None) -> str:
    """La pince telle que le bras l'orientera, dessinee sur l'objet.

    Meme regle que le jumeau, via mors.py : perpendiculaire a l'axe vu,
    puis ramenee dans la fenetre que la case laisse passer. Le trait orange
    est la direction d'ouverture, les deux barres les mors. Si la case a
    borne l'angle, le trait voulu est dessine en pointilles a cote.
    """
    xp, yp = _plan.point(H, x, y)
    psi = None if angle_img is None else _mors.pliage(_plan.lacet(H, x, y, float(angle_img)))
    a, voulu, borne = _mors.mors_pour(nom, psi)
    Hinv = np.linalg.inv(H)

    def px(xm: float, ym: float) -> tuple[int, int]:
        v = Hinv @ np.array([xm, ym, 1.0])
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    def trace(ang: float, coul: Any, plein: bool) -> None:
        ux, uy = _mors.ouverture(ang)
        demi = 0.035                       # 70 mm d'ouverture dessinee
        p1, p2 = px(xp - ux * demi, yp - uy * demi), px(xp + ux * demi, yp + uy * demi)
        if plein:
            cv2.line(vis, p1, p2, coul, 2)
            for s in (-1.0, 1.0):          # les mors : barres perpendiculaires
                cx, cy = xp + s * ux * demi, yp + s * uy * demi
                q1 = px(cx - uy * 0.0145, cy + ux * 0.0145)
                q2 = px(cx + uy * 0.0145, cy - ux * 0.0145)
                cv2.line(vis, q1, q2, coul, 4)
        else:
            n = 12
            for i in range(0, n, 2):
                f1, f2 = -1.0 + 2.0 * i / n, -1.0 + 2.0 * (i + 1) / n
                cv2.line(vis, px(xp + ux * demi * f1, yp + uy * demi * f1),
                         px(xp + ux * demi * f2, yp + uy * demi * f2), coul, 1)

    if borne:
        trace(voulu, ORANGE, False)
    trace(a, ORANGE, True)
    return f"mors {a:+.0f}" + (f" (voulu {voulu:+.0f}, borne par la case)" if borne else "")


def noms_des_cases() -> dict[int, str]:
    d = json.loads((pathlib.Path(__file__).resolve().parent / "cases.json")
                   .read_text(encoding="utf-8"))["cases"]
    return {int(k): str(e["nom"]) for k, e in d.items()}


def dessiner_plateau(cv2: Any, vis: Any, H: np.ndarray) -> None:
    """Les 9 cases du plateau simule, projetees sur l'image."""
    d = json.loads((pathlib.Path(__file__).resolve().parent / "cases.json")
                   .read_text(encoding="utf-8"))["cases"]
    Hinv = np.linalg.inv(H)

    def px(xm: float, ym: float) -> tuple[int, int]:
        v = Hinv @ np.array([xm, ym, 1.0])
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    for k, e in sorted(d.items(), key=lambda kv: int(kv[0])):
        cx, cy = (float(t) for t in e["centre_plateau"])
        sx, sy = _plan.taille_case(e)
        pts = [px(cx - sx / 2, cy - sy / 2), px(cx + sx / 2, cy - sy / 2),
               px(cx + sx / 2, cy + sy / 2), px(cx - sx / 2, cy + sy / 2)]
        cv2.polylines(vis, [np.array(pts, np.int32)], True, GRIS, 1)
        q = px(cx, cy)
        cv2.putText(vis, str(k), (q[0] - 5, q[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, GRIS, 1)
    a, b = px(0.0, 0.0), px(0.12, 0.0)
    cv2.arrowedLine(vis, a, b, ROUGE, 2, tipLength=0.3)
    cv2.putText(vis, "avant", (b[0] + 4, b[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, ROUGE, 1)


def recaler(cv2: Any, fenetre: str, img: Any) -> np.ndarray | None:
    """Cliquer les 4 coins sur l'image gelee, et rendre la nouvelle homographie.

    On reste dans la meme fenetre : l'interet est de revoir la grille se
    poser sur la planche juste apres, et de recommencer tout de suite si
    elle tombe a cote.
    """
    pts: list[tuple[int, int]] = []

    def au_clic(ev: int, x: int, y: int, _f: int, _p: Any) -> None:
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.setMouseCallback(fenetre, au_clic)
    while True:
        vis = img.copy()
        for i, q in enumerate(pts):
            cv2.circle(vis, q, 6, ROUGE, -1)
            cv2.putText(vis, f"{i + 1} {_plan.COINS[i]}", (q[0] + 8, q[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, ROUGE, 2)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, np.int32)], len(pts) == 4, JAUNE, 1)
        msg = (f"clique le coin {_plan.COINS[len(pts)]} du plateau" if len(pts) < 4
               else "entree = valider, c = recommencer, echap = annuler")
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (20, 26, 36), -1)
        cv2.putText(vis, msg, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, JAUNE, 2)
        cv2.imshow(fenetre, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("c"):
            pts.clear()
        elif k == 27:
            cv2.setMouseCallback(fenetre, lambda *a: None)
            return None
        elif k in (13, 10) and len(pts) == 4:
            break
    cv2.setMouseCallback(fenetre, lambda *a: None)
    coins = np.array(pts, dtype=np.float64)
    H = _plan.calculer(coins)
    _plan.enregistrer(H, coins, (img.shape[1], img.shape[0]))
    print(f"[VUE] calibration enregistree : {pts}", flush=True)
    return H


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vision", required=True, help="Clone de visual-recognition")
    p.add_argument("--source", default="2", help="Camera : 2, 0, rs, une video")
    p.add_argument("--conf", type=float, default=0.5, help="Confiance YOLO minimale")
    p.add_argument("--rogne", default=None, help="Recadrage : x1,y1,x2,y2")
    a = p.parse_args()

    v = pathlib.Path(a.vision).expanduser().resolve()
    sys.path.insert(0, str(v))
    import cv2  # type: ignore
    from medvision import Pipeline  # type: ignore
    from medvision.camera import open_source  # type: ignore

    H = _plan.charger()
    if H is None:
        print("[VUE] homographie non reglee : appuie sur c pour cliquer les "
              "4 coins du plateau sur l'image.", flush=True)
    noms = noms_des_cases()
    pipe = Pipeline(conf=float(a.conf), auto_calibrate=False)
    print(f"[VUE] {'GPU' if pipe.device == 0 else 'CPU'} ; q pour quitter, s pour "
          f"enregistrer une image", flush=True)

    n = 0
    fenetre = "TARS-Med : ce que la camera voit"
    cv2.namedWindow(fenetre)
    for _nom, img in open_source(str(a.source)):
        if a.rogne:
            from centrale import rogner, lire_rogne  # type: ignore
            img = rogner(img, lire_rogne(a.rogne))
        metas = pipe.process(img)
        vis = img.copy()
        if H is not None:
            dessiner_plateau(cv2, vis, H)
        lignes: list[str] = []
        for m in metas:
            if not m.get("vu"):
                continue
            classe = str(m.get("objet"))
            banc = YOLO_VERS_BANC.get(classe, "?")
            x, y = int(m["x"]), int(m["y"])
            case: int | None = None
            if H is not None:
                xm, ym = _plan.point(H, float(x), float(y))
                case = _plan.case_la_plus_proche(xm, ym)
            # La boite n'est pas dans meta : on marque le centre, qui est
            # justement le point qui decide de la case.
            cv2.circle(vis, (x, y), 7, VERT, 2)
            cv2.drawMarker(vis, (x, y), VERT, cv2.MARKER_CROSS, 16, 2)
            etiq = f"{classe} {m.get('conf')}"
            if H is not None and banc != "?":
                etiq_mors = dessiner_pince(cv2, vis, H, float(x), float(y), banc, m.get("angle"))
            else:
                etiq_mors = ""
            if case is not None:
                dedans = noms.get(case, "?")
                etiq += f" -> case {case} ({dedans})"
                if dedans != banc:
                    etiq += "  DESACCORD"
            for coul, ep in ((( 0, 0, 0), 4), (JAUNE if case else VERT, 1)):
                cv2.putText(vis, etiq, (x + 12, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, coul, ep)
                if etiq_mors:
                    cv2.putText(vis, etiq_mors, (x + 12, y + 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, coul if ep == 4 else ORANGE, ep)
            if m.get("angle") is not None:
                t = np.radians(float(m["angle"]))
                dx, dy = int(40 * np.cos(t)), int(-40 * np.sin(t))
                cv2.line(vis, (x - dx, y - dy), (x + dx, y + dy), VERT, 2)
            lignes.append(etiq)
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 22), (20, 26, 36), -1)
        cv2.putText(vis, f"{len(lignes)} objet(s)"
                    + ("" if H is not None else "  —  homographie NON reglee"),
                    (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, VERT, 1)
        cv2.putText(vis, "c = recaler le plateau", (vis.shape[1] - 190, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, JAUNE, 1)
        cv2.imshow(fenetre, vis)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("c"):
            neuf = recaler(cv2, fenetre, img)
            if neuf is not None:
                H = neuf
            continue
        if k == ord("s"):
            n += 1
            f = f"vue_debug_{n:02d}.jpg"
            cv2.imwrite(f, vis)
            print(f"[VUE] {f}", flush=True)
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

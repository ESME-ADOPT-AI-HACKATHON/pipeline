"""Des pixels de la camera aux metres du plateau : une homographie a 4 points.

La vision rend le centre d'un objet en PIXELS et son axe en degres dans
l'image. Le bras, lui, veut un point en metres dans le repere du plateau
(x vers l'avant, y a gauche du robot) et un lacet dans ce meme repere.

Les objets sont poses sur un plan, celui du plateau. Deux vues d'un meme
plan sont liees par une homographie, qui se determine avec quatre points
dont on connait les deux versions. On prend les quatre coins du plateau :
leurs pixels sont lus une fois sur une image, leurs metres se deduisent de
cases.json. Ensuite n'importe quel pixel se convertit.

Ce que ca suppose, et qu'il faut tenir :
  * la camera ne bouge plus apres le reglage ;
  * les objets sont poses sur le plateau, pas empiles. Un objet en hauteur
    sera projete trop loin, l'erreur valant sa hauteur fois la tangente de
    l'angle de vue ;
  * les coins donnes sont bien ceux du plateau, dans l'ordre.

    python3 plan_image.py --image diag_vue/1_vue.jpg --clic
    python3 plan_image.py --coins 120,80,500,95,515,370,105,355
    python3 plan_image.py --verifier
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

FICHIER: pathlib.Path = pathlib.Path(__file__).resolve().parent / "plan_image.json"
CASES: pathlib.Path = pathlib.Path(__file__).resolve().parent / "cases.json"
# Ordre impose des coins, le meme pour les pixels et pour les metres.
COINS: tuple[str, ...] = ("avant-gauche", "avant-droit", "arriere-droit", "arriere-gauche")


def taille_case(e: dict[str, Any]) -> tuple[float, float]:
    """Dimensions d'une case en (x, y), metres.

    Dans cases.json, `taille` est donnee dans l'ordre [y, x] : la largeur
    le long de y d'abord, la profondeur le long de x ensuite. Verifie en
    comptant les chevauchements : avec [x, y] six paires de cases se
    recouvrent, ce qui est impossible ; avec [y, x], aucune. Le plateau
    mesure alors 268 mm de profondeur sur 390 de large, ce qui est aussi
    la taille de la planche du pole vision.
    """
    a, b = (float(v) for v in e["taille"])
    return b, a


def etendue_plateau() -> tuple[float, float, float, float]:
    """Bords du plateau dans son repere : x_min, x_max, y_min, y_max, en metres.

    Deduits des centres et des tailles de cases, donc toujours d'accord avec
    la scene : si le pole modelisation change le plateau, ceci suit.
    """
    d: dict[str, Any] = json.loads(CASES.read_text(encoding="utf-8"))
    xs: list[float] = []
    ys: list[float] = []
    for e in d["cases"].values():
        cx, cy = (float(v) for v in e["centre_plateau"])
        sx, sy = taille_case(e)
        xs += [cx - sx / 2.0, cx + sx / 2.0]
        ys += [cy - sy / 2.0, cy + sy / 2.0]
    return min(xs), max(xs), min(ys), max(ys)


def coins_metres() -> np.ndarray:
    """Les 4 coins du plateau en metres, dans l'ordre de COINS.

    y est a gauche du robot, donc le coin "avant-gauche" est a x max et y max.
    """
    x0, x1, y0, y1 = etendue_plateau()
    return np.array([[x1, y1], [x1, y0], [x0, y0], [x0, y1]], dtype=np.float64)


def calculer(coins_px: np.ndarray) -> np.ndarray:
    """Homographie pixels -> metres, depuis les 4 coins en pixels."""
    import cv2  # type: ignore
    if coins_px.shape != (4, 2):
        raise ValueError("il faut exactement 4 coins, dans l'ordre " + ", ".join(COINS))
    return cv2.getPerspectiveTransform(coins_px.astype(np.float32),
                                       coins_metres().astype(np.float32)).astype(np.float64)


def _applique(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Un point pixel (2,) -> point plateau (2,), en metres."""
    v: np.ndarray = H @ np.array([float(p[0]), float(p[1]), 1.0])
    if abs(v[2]) < 1e-12:
        raise ValueError("point a l'infini : les coins sont probablement faux")
    return v[:2] / v[2]


def point(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Centre d'un objet en pixels -> (x, y) en metres dans le plateau."""
    p = _applique(H, np.array([x, y]))
    return float(p[0]), float(p[1])


def lacet(H: np.ndarray, x: float, y: float, angle_deg: float,
          long_px: float = 40.0) -> float:
    """Axe d'un objet dans l'image -> lacet en degres dans le plateau.

    Un angle ne se transporte pas tel quel par une homographie : on projette
    les deux bouts d'un petit segment porte par l'axe, et on mesure l'angle
    du segment projete. Leur `angle` est anti-horaire, 0 = horizontal, et y
    descend dans une image : d'ou le signe sur dy.
    """
    a: float = np.radians(float(angle_deg))
    dx, dy = np.cos(a) * long_px / 2.0, -np.sin(a) * long_px / 2.0
    p1 = _applique(H, np.array([x - dx, y - dy]))
    p2 = _applique(H, np.array([x + dx, y + dy]))
    return float(np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])))


def case_la_plus_proche(xm: float, ym: float) -> int:
    """Case dont le centre est le plus proche du point, en metres.

    `prendre()` a besoin d'une case pour jouer son approche, meme quand le
    point de prise vient de la vision : on lui donne celle au-dessus de
    laquelle le bras descend reellement.
    """
    d: dict[str, Any] = json.loads(CASES.read_text(encoding="utf-8"))
    best: tuple[float, int] | None = None
    for k, e in d["cases"].items():
        cx, cy = (float(v) for v in e["centre_plateau"])
        dist: float = (cx - xm) ** 2 + (cy - ym) ** 2
        if best is None or dist < best[0]:
            best = (dist, int(k))
    assert best is not None
    return best[1]


def controle(H: np.ndarray, img: Any, sortie: pathlib.Path) -> None:
    """Dessine les 9 cases du plateau SIMULE sur la photo reelle.

    C'est le seul controle qui vaut : si la case que la simulation appelle 9
    se dessine sur vos ciseaux reels, la calibration est bonne. Si elle
    tombe ailleurs, les coins sont permutes, et aucune table de chiffres ne
    le dirait aussi vite.
    """
    import cv2  # type: ignore
    d: dict[str, Any] = json.loads(CASES.read_text(encoding="utf-8"))
    Hinv: np.ndarray = np.linalg.inv(H)

    def px(xm: float, ym: float) -> tuple[int, int]:
        v = Hinv @ np.array([xm, ym, 1.0])
        return int(round(v[0] / v[2])), int(round(v[1] / v[2]))

    vis = img.copy()
    for k, e in sorted(d["cases"].items(), key=lambda kv: int(kv[0])):
        cx, cy = (float(t) for t in e["centre_plateau"])
        sx, sy = taille_case(e)
        coins = [px(cx - sx / 2, cy - sy / 2), px(cx + sx / 2, cy - sy / 2),
                 px(cx + sx / 2, cy + sy / 2), px(cx - sx / 2, cy + sy / 2)]
        cv2.polylines(vis, [np.array(coins, np.int32)], True, (0, 230, 255), 2)
        q = px(cx, cy)
        for coul, ep in (((0, 0, 0), 5), ((0, 230, 255), 2)):
            cv2.putText(vis, f"{k} {e['nom'][:9]}", (q[0] - 30, q[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, coul, ep)
    # Le sens : une fleche du centre vers l'avant du plateau (x croissant).
    c0, c1 = px(0.0, 0.0), px(0.12, 0.0)
    cv2.arrowedLine(vis, c0, c1, (0, 0, 255), 3, tipLength=0.3)
    cv2.putText(vis, "avant (vers le robot)", (c1[0] + 6, c1[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imwrite(str(sortie), vis)
    print(f"[PLAN] controle visuel ecrit dans {sortie}", flush=True)
    print("       Les 9 cases dessinees sont celles de la SIMULATION. Si la case 9 "
          "ne tombe pas sur vos ciseaux reels, les coins sont permutes.", flush=True)


def enregistrer(H: np.ndarray, coins_px: np.ndarray, taille: tuple[int, int] | None) -> None:
    """Garde l'homographie, pour ne la regler qu'une fois."""
    FICHIER.write_text(json.dumps({
        "H": H.tolist(), "coins_px": coins_px.tolist(),
        "coins_m": coins_metres().tolist(), "ordre": list(COINS),
        "taille_image": list(taille) if taille else None,
    }, indent=1), encoding="utf-8")


_VU: list[float] = [-1.0]   # date du fichier au dernier chargement


def charger() -> np.ndarray | None:
    """L'homographie enregistree, ou None si le reglage n'a pas ete fait."""
    if not FICHIER.exists():
        _VU[0] = -1.0
        return None
    _VU[0] = FICHIER.stat().st_mtime
    return np.array(json.loads(FICHIER.read_text(encoding="utf-8"))["H"], dtype=np.float64)


def charger_si_change(H: np.ndarray | None) -> tuple[np.ndarray | None, bool]:
    """Recharge l'homographie si le fichier a change depuis la derniere lecture.

    La fenetre de controle permet de recalibrer a chaud ; sans cette
    relecture, la centrale continuerait d'utiliser l'ancien reglage et
    annoncerait des cases fausses alors que la fenetre, elle, en montre des
    justes. Deux verites en meme temps, c'est le genre de piege qui fait
    perdre une demonstration.
    """
    if not FICHIER.exists():
        return H, False
    m = FICHIER.stat().st_mtime
    if m == _VU[0]:
        return H, False
    return charger(), True


def image_camera(source: str, chauffe: int = 12) -> Any:
    """Une image prise maintenant sur la camera, pour ne pas cliquer sur
    une photo qui ne correspond plus a ce qu'elle voit."""
    import cv2  # type: ignore
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    img = None
    for _ in range(max(1, chauffe)):
        ok, f = cap.read()
        if ok:
            img = f
    cap.release()
    if img is None:
        raise ValueError(f"aucune image sur la source {source}")
    return img


def _clics(chemin: str, img: Any = None) -> tuple[np.ndarray, tuple[int, int], Any]:
    """Les 4 coins cliques sur une image, dans l'ordre de COINS."""
    import cv2  # type: ignore
    if img is None:
        img = cv2.imread(str(chemin))
    if img is None:
        raise ValueError(f"image illisible : {chemin}")
    pts: list[tuple[int, int]] = []

    def au_clic(ev: int, x: int, y: int, _f: int, _p: Any) -> None:
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow("coins")
    cv2.setMouseCallback("coins", au_clic)
    while True:
        vis = img.copy()
        for i, q in enumerate(pts):
            cv2.circle(vis, q, 6, (0, 0, 255), -1)
            cv2.putText(vis, f"{i + 1} {COINS[i]}", (q[0] + 8, q[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        if len(pts) < 4:
            cv2.putText(vis, f"clique le coin {COINS[len(pts)]} du plateau",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(vis, "entree = valider, c = recommencer", (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("coins", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("c"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k == 27:
            raise KeyboardInterrupt
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float64), (img.shape[1], img.shape[0]), img


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", default=None, help="Image sur laquelle cliquer les coins")
    p.add_argument("--clic", action="store_true", help="Cliquer les coins (demande un ecran)")
    p.add_argument("--camera", default=None,
                   help="Prendre l'image sur cette camera au lieu d'un fichier (ex. 2)")
    p.add_argument("--coins", default=None,
                   help="Les 4 coins en pixels, sans ecran : x1,y1,x2,y2,x3,y3,x4,y4 dans l'ordre "
                        + ", ".join(COINS))
    p.add_argument("--verifier", action="store_true", help="Relire le reglage enregistre")
    p.add_argument("--recalculer", action="store_true",
                   help="Refaire l'homographie depuis les clics deja enregistres, apres "
                        "une correction de la geometrie du plateau. Evite de recliquer")
    p.add_argument("--pivoter", type=int, default=None, choices=(1, 2, 3),
                   help="Tourner le reglage d'un quart de tour (1), d'un demi (2) ou de "
                        "trois quarts (3), sans recliquer. A utiliser quand la planche "
                        "etait posee dans l'autre sens")
    a = p.parse_args()

    x0, x1, y0, y1 = etendue_plateau()
    print(f"[PLAN] plateau : x de {x0:+.3f} a {x1:+.3f} m, y de {y0:+.3f} a {y1:+.3f} m "
          f"({(x1 - x0) * 1000:.0f} x {(y1 - y0) * 1000:.0f} mm)", flush=True)

    if a.verifier:
        H = charger()
        if H is None:
            print(f"[PLAN] aucun reglage dans {FICHIER.name}", flush=True)
            return 1
        d = json.loads(FICHIER.read_text(encoding="utf-8"))
        print(f"[PLAN] regle sur {d['taille_image']}, coins {d['coins_px']}", flush=True)
        for nom, (px, m) in zip(COINS, zip(d["coins_px"], d["coins_m"])):
            xm, ym = point(H, px[0], px[1])
            err = 1000.0 * float(np.hypot(xm - m[0], ym - m[1]))
            print(f"         {nom:14} pixel {px} -> {xm:+.3f},{ym:+.3f} m "
                  f"(ecart {err:.1f} mm)", flush=True)
        return 0

    if a.recalculer:
        if not FICHIER.exists():
            print(f"[PLAN] rien a recalculer, {FICHIER.name} n'existe pas", flush=True)
            return 1
        d = json.loads(FICHIER.read_text(encoding="utf-8"))
        coins_px = np.array(d["coins_px"], dtype=np.float64)
        H = calculer(coins_px)
        enregistrer(H, coins_px, tuple(d["taille_image"]) if d.get("taille_image") else None)
        print("[PLAN] homographie refaite depuis les clics existants", flush=True)
        for nom, q in zip(COINS, coins_px):
            xm, ym = point(H, q[0], q[1])
            print(f"         {nom:14} -> {xm:+.3f}, {ym:+.3f} m", flush=True)
        return 0

    if a.pivoter is not None:
        # Les clics restent valables : c'est leur affectation aux coins du
        # plateau qui tourne. On decale donc la liste des pixels, ce qui
        # revient a dire « ce que j'appelais avant-gauche est en fait
        # arriere-droit », sans redemander un ecran a personne.
        if not FICHIER.exists():
            print(f"[PLAN] rien a pivoter, {FICHIER.name} n'existe pas", flush=True)
            return 1
        d = json.loads(FICHIER.read_text(encoding="utf-8"))
        px = np.array(d["coins_px"], dtype=np.float64)
        k = int(a.pivoter) % 4
        coins_px = np.roll(px, -k, axis=0)
        H = calculer(coins_px)
        enregistrer(H, coins_px, tuple(d["taille_image"]) if d.get("taille_image") else None)
        print(f"[PLAN] pivote de {90 * k} degres", flush=True)
        for nom, q in zip(COINS, coins_px):
            xm, ym = point(H, q[0], q[1])
            print(f"         {nom:14} pixel {q.tolist()} -> {xm:+.3f}, {ym:+.3f} m", flush=True)
        return 0

    if a.coins:
        v = [float(t) for t in str(a.coins).replace(" ", "").split(",")]
        if len(v) != 8:
            print("[PLAN] --coins attend 8 nombres", flush=True)
            return 2
        coins_px = np.array(v, dtype=np.float64).reshape(4, 2)
        taille, vue = None, None
    elif a.clic and (a.image or a.camera):
        vue = image_camera(str(a.camera)) if a.camera else None
        coins_px, taille, vue = _clics(str(a.image or ""), vue)
    else:
        print("[PLAN] donne --coins, ou --clic avec --camera N ou --image fichier",
              flush=True)
        return 2

    H = calculer(coins_px)
    enregistrer(H, coins_px, taille)
    if vue is not None:
        controle(H, vue, FICHIER.with_name("plan_image_controle.jpg"))
    print(f"[PLAN] homographie enregistree dans {FICHIER.name}", flush=True)
    for nom, px in zip(COINS, coins_px):
        xm, ym = point(H, px[0], px[1])
        print(f"         {nom:14} pixel {px.tolist()} -> {xm:+.3f}, {ym:+.3f} m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

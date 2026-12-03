"""Ce que la camera voit, et ce que le detecteur de cases en comprend.

A lancer quand `--calibrer` repete que les 9 cases ne sont pas visibles.
Ecrit quatre images dans --sortie, a regarder dans cet ordre :

  1_vue.jpg      l'image brute de la camera. Le plateau est-il dedans, entier,
                 net, et pas a contre-jour ?
  2_masque.jpg   LA question. Leur detecteur ne cherche pas des cases, il
                 cherche de la couleur saturee (MIN_SAT=110, MIN_VAL=60) :
                 des zones colorees separees par des bandes blanches. Le
                 masque est ce qu'il voit. En blanc ce qu'il retient. Si le
                 plateau apparait noir, il n'est pas assez colore pour ce
                 detecteur, et aucun reglage de cadrage n'y changera rien.
  3_zones.jpg    les composantes assez grandes qu'il a gardees, numerotees.
                 Il en faut exactement 9 pour que le reperage reussisse.
  4_yolo.jpg     les objets detectes par le modele, independamment des cases.
                 La detection d'objets peut tres bien marcher alors que le
                 reperage de planche echoue : ce sont deux mecanismes separes.

    python3 diag_vue.py --vision ~/visual-recognition --source tele
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vision", required=True, help="Clone de visual-recognition")
    p.add_argument("--depot", default=".", help="Clone de sim2real")
    p.add_argument("--source", default="tele", help="tele, rs, 0, une video, une image")
    p.add_argument("--flux", default="tete", choices=("tete", "poignet_g", "poignet_d"))
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--sortie", default="diag_vue", help="Dossier des images")
    p.add_argument("--chauffe", type=int, default=10,
                   help="Images jetees avant la mesure, le temps que l'expo se stabilise")
    a = p.parse_args()

    vision: pathlib.Path = pathlib.Path(a.vision).expanduser().resolve()
    depot: pathlib.Path = pathlib.Path(a.depot).expanduser().resolve()
    sortie: pathlib.Path = pathlib.Path(a.sortie).expanduser().resolve()
    sortie.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(depot))
    sys.path.insert(0, str(vision))
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    from vision_pont import images  # type: ignore
    from medvision.board import GAP, MIN_SAT, MIN_VAL, N_CELLS, detect_cells  # type: ignore

    flux = images(str(a.source), vision, depot, str(a.host), str(a.flux))
    img = None
    for i, f in enumerate(flux):
        img = f
        if i >= int(a.chauffe):
            break
    if img is None:
        print("[DIAG] aucune image recue de la source", flush=True)
        return 1
    h, w = img.shape[:2]
    print(f"[DIAG] image {w}x{h}", flush=True)
    cv2.imwrite(str(sortie / "1_vue.jpg"), img)

    # 2. le masque exact sur lequel leur detecteur travaille
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2HSV)
    brut = ((hsv[..., 1] > MIN_SAT) & (hsv[..., 2] > MIN_VAL)).astype(np.uint8)
    k = max(5, int(0.02 * max(h, w)) | 1)
    masque = cv2.morphologyEx(brut, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    part: float = 100.0 * float(masque.mean())
    cv2.imwrite(str(sortie / "2_masque.jpg"), masque * 255)
    print(f"[DIAG] pixels assez colores pour le detecteur : {part:.1f} % de l'image", flush=True)

    # 3. les composantes assez grandes, celles parmi lesquelles il cherche ses 9 cases
    n, lab, st, _ = cv2.connectedComponentsWithStats(masque)
    aire = h * w
    grandes = sorted((i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.005 * aire),
                     key=lambda i: -st[i, cv2.CC_STAT_AREA])
    vis = img.copy()
    for rang, i in enumerate(grandes):
        cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        cv2.drawContours(vis, [cv2.convexHull(c)], -1, (255, 0, 255), 2)
        cx, cy = c.mean(axis=0).reshape(-1).astype(int)[:2]
        for coul, ep in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(vis, str(rang + 1), (int(cx) - 8, int(cy) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, coul, ep)
    cv2.imwrite(str(sortie / "3_zones.jpg"), vis)
    print(f"[DIAG] zones colorees assez grandes : {len(grandes)} (il en faut {N_CELLS})", flush=True)
    for rang, i in enumerate(grandes[:12]):
        pc: float = 100.0 * st[i, cv2.CC_STAT_AREA] / aire
        print(f"         zone {rang + 1} : {pc:.1f} % de l'image", flush=True)

    cellules = detect_cells(img)
    print(f"[DIAG] detect_cells en retient {len(cellules)} apres regroupement "
          f"(ecart max entre voisines : {GAP:.0%} de l'image)", flush=True)

    # 4. la detection d'objets, independante du reperage de planche
    from medvision import Pipeline  # type: ignore
    pipe = Pipeline(auto_calibrate=False)
    vus = pipe.detect(img)
    ann = img.copy()
    for cls, (box, sc) in vus.items():
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(ann, f"{pipe.names[cls]} {sc:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(sortie / "4_yolo.jpg"), ann)
    print(f"[DIAG] objets detectes : "
          + (", ".join(f"{pipe.names[c]} {s:.2f}" for c, (_b, s) in vus.items()) or "aucun"),
          flush=True)

    print(f"[DIAG] images ecrites dans {sortie}", flush=True)
    if len(cellules) != N_CELLS:
        print("[DIAG] regarde 2_masque.jpg en premier : si le plateau y est noir, "
              "il n'est pas assez colore pour ce detecteur.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

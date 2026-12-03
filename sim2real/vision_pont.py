"""Vision -> numero de case -> g1d_pont_reel.py, sans toucher au pont.

La vision du pole reconnaissance (medvision.Pipeline) sait deja dire dans
quelle case se trouve chaque objet. Ce script ne fait que trois choses :

  1. lire les images (RealSense du torse, TeleImager du G1-D, ou webcam) ;
  2. demander a leur Pipeline ce qu'elle voit, et filtrer ce qui n'est pas
     sur du solide (objet perdu, confiance faible, planche non reperee) ;
  3. lancer `g1d_pont_reel.py --case N --tendre --envoyer` en sous-processus.

Le pont n'est pas modifie et son code d'execution n'est pas recopie : c'est
le chemin deja valide qui pilote le bras. La vision ne lui donne qu'un
entier. Consequence pratique : la vision tourne dans son python (torch,
ultralytics) et le pont dans le venv (cyclonedds, unitree_sdk2py), sans
que l'un ait besoin des paquets de l'autre.

Par defaut ce script N'ENVOIE RIEN : il affiche ce qu'il voit et ce qu'il
lancerait. Il faut --lancer pour qu'un bras bouge.

    # voir ce que la vision comprend, sans robot
    python3 vision_pont.py --vision ~/visual-recognition --source rs

    # reperer les 9 cases une fois pour toutes (exige les 9 visibles)
    python3 vision_pont.py --vision ~/visual-recognition --source rs --calibrer

    # pour de vrai, sur les seules cases validees sur le robot
    python3 vision_pont.py --vision ~/visual-recognition --source rs \
        --python .venv/bin/python --cases 7,9 --lancer
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
from typing import Any, Iterator

# Classe YOLO (anglais) -> nom de l'objet dans cases_plateau9.json (francais).
# Sert UNIQUEMENT a recouper ce que la vision voit avec ce que le plateau
# declare : un desaccord est signale, jamais bloquant, parce que c'est la
# case donnee par la vision qui fait foi, pas le nom.
NOMS: dict[str, str] = {
    "syringe": "seringue",
    "scissors": "ciseaux",
    "paracetamol": "doliprane",
    "saline_solution": "serum_phy",
    "bandage": "gaz",
    "surgical_tape": "micropore",
    "adhesive_refill": "rouleau",
}


def images_teleimager(depot: pathlib.Path, host: str, flux: str) -> Iterator[Any]:
    """Images BGR depuis les cameras reelles du G1-D (TeleImager, ZMQ).

    A utiliser si la camera n'est pas enumeree sur cette machine : le pont
    TeleImager sert la tete et les deux poignets depuis le robot lui-meme.
    """
    import cv2  # type: ignore
    sys.path.insert(0, str(depot / "mujoco"))
    from teleimager_bridge import TeleimagerBridge, TeleimagerConfig  # type: ignore

    pont = TeleimagerBridge(TeleimagerConfig(host=host))
    print(f"[VISION] TeleImager {host} ({pont.status}), flux {flux}", flush=True)
    champ: str = {"tete": "head_rgb", "poignet_g": "wrist_l_rgb", "poignet_d": "wrist_r_rgb"}[flux]
    while True:
        rgb = getattr(pont.read_frames(), champ)
        if rgb is None or rgb.size == 0:
            time.sleep(0.05)
            continue
        yield cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def images(source: str, vision: pathlib.Path, depot: pathlib.Path, host: str,
           flux: str) -> Iterator[Any]:
    """Images BGR, quelle que soit la source.

    `tele` passe par le robot ; tout le reste est delegue a leur propre
    `medvision.camera.open_source` (rs = RealSense, 0/1 = webcam, un
    fichier video, une image ou un dossier d'images).
    """
    if source == "tele":
        yield from images_teleimager(depot, host, flux)
        return
    sys.path.insert(0, str(vision))
    from medvision.camera import open_source  # type: ignore
    for _nom, img in open_source(source):
        yield img


def retenir(metas: list[dict[str, Any]], conf: float, cases: set[int],
            objet: str | None) -> dict[str, Any] | None:
    """La detection sur laquelle on accepte d'envoyer un bras, ou None.

    Quatre filtres, et chacun correspond a un piege reel de leur pipeline :
      - `vu` : une boite est gardee jusqu'a 5 images apres la perte de
        l'objet. Sans ce filtre le robot va chercher ce qui n'est plus la.
      - `case` : vaut None tant que les 9 cases ne sont pas reperees, ou si
        l'objet est hors planche.
      - `cases` : sur le robot, seules certaines cases planifient.
      - `objet` : pour n'obeir qu'a un objet nomme (la commande vocale).
    La meilleure confiance gagne si plusieurs passent.
    """
    retenues: list[dict[str, Any]] = []
    for m in metas:
        if not m.get("vu") or m.get("case") is None:
            continue
        if float(m.get("conf", 0.0)) < conf or int(m["case"]) not in cases:
            continue
        if objet is not None and m.get("objet") != objet:
            continue
        retenues.append(m)
    if not retenues:
        return None
    return max(retenues, key=lambda m: float(m.get("conf", 0.0)))


def commande(python: str, case: int, attente: float, depot: pathlib.Path,
             iface: str, domaine: int, envoyer: bool) -> list[str]:
    """La ligne de commande du pont, exactement celle validee a la main."""
    cmd: list[str] = [python, str(depot / "g1d_pont_reel.py"),
                      "--interface", iface, "--domain", str(domaine),
                      "--case", str(case), "--tendre", "--attente", f"{attente:g}"]
    if envoyer:
        cmd.append("--envoyer")
    return cmd


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vision", required=True, help="Clone de visual-recognition")
    p.add_argument("--depot", default=".", help="Clone de sim2real (ou est g1d_pont_reel.py)")
    p.add_argument("--source", default="rs", help="rs (RealSense), tele (cameras du robot), 0 (webcam), video, dossier")
    p.add_argument("--flux", default="tete", choices=("tete", "poignet_g", "poignet_d"),
                   help="Camera du robot, si --source tele")
    p.add_argument("--host", default="192.168.123.164", help="Serveur TeleImager")
    p.add_argument("--python", default=sys.executable, help="Python qui lance le pont (celui du venv)")
    p.add_argument("--interface", default="enp2s0")
    p.add_argument("--domain", type=int, default=0)
    p.add_argument("--cases", default="7,9", help="Cases autorisees ; celles qui planifient sur le robot")
    p.add_argument("--objet", default=None, help="N'obeir qu'a cet objet (nom YOLO, ex. scissors)")
    p.add_argument("--conf", type=float, default=0.6, help="Confiance minimale pour envoyer un bras")
    p.add_argument("--attente", type=float, default=8.0, help="Maintien sur Present, en secondes")
    p.add_argument("--stable", type=int, default=3,
                   help="Images d'affilee ou la meme case doit etre vue avant d'envoyer")
    p.add_argument("--calibrer", action="store_true", help="Reperer les 9 cases, puis sortir")
    p.add_argument("--lancer", action="store_true", help="Envoyer pour de vrai (sinon on affiche seulement)")
    a = p.parse_args()

    vision: pathlib.Path = pathlib.Path(a.vision).expanduser().resolve()
    depot: pathlib.Path = pathlib.Path(a.depot).expanduser().resolve()
    for chemin, quoi in ((vision / "medvision", "medvision"), (depot / "g1d_pont_reel.py", "g1d_pont_reel.py")):
        if not chemin.exists():
            print(f"[VISION] introuvable : {chemin} ({quoi})", flush=True)
            return 2
    cases: set[int] = {int(x) for x in str(a.cases).split(",") if x.strip()}

    sys.path.insert(0, str(vision))
    from medvision import Pipeline  # type: ignore

    flux = images(str(a.source), vision, depot, str(a.host), str(a.flux))
    pipe = Pipeline(auto_calibrate=not a.calibrer)
    print(f"[VISION] cases autorisees {sorted(cases)}, confiance >= {a.conf}, "
          f"{'ENVOI REEL' if a.lancer else 'affichage seul'}", flush=True)

    if a.calibrer:
        for img in flux:
            if pipe.calibrate_board(img):
                print("[VISION] 9 cases reperees et gardees dans data/board.json", flush=True)
                return 0
            print("[VISION] les 9 cases ne sont pas toutes visibles, je reessaie", flush=True)
        print("[VISION] plus d'images, reperage echoue", flush=True)
        return 1

    vus: list[int] = []
    for img in flux:
        metas: list[dict[str, Any]] = pipe.process(img)
        if not pipe.board.ok:
            print("[VISION] planche pas reperee : toutes les cases sont None. "
                  "Lance --calibrer avec les 9 cases visibles.", flush=True)
            time.sleep(1.0)
            continue
        m = retenir(metas, float(a.conf), cases, a.objet)
        if m is None:
            vus.clear()
            continue
        case: int = int(m["case"])
        vus = (vus + [case])[-int(a.stable):]
        attendu: str | None = NOMS.get(str(m["objet"]))
        print(f"[VISION] {m['objet']}"
              + (f" ({attendu})" if attendu else " (pas dans ma table de noms)")
              + f" case {case} conf {m['conf']} angle {m['angle']} "
                f"taille {m['longueur_mm']}x{m['largeur_mm']} mm "
                f"[{len(vus)}/{a.stable}]", flush=True)
        if len(vus) < int(a.stable) or len(set(vus)) != 1:
            continue
        cmd: list[str] = commande(str(a.python), case, float(a.attente), depot,
                                  str(a.interface), int(a.domain), bool(a.lancer))
        print("[VISION] " + ("je lance : " if a.lancer else "je lancerais : ")
              + " ".join(cmd), flush=True)
        if not a.lancer:
            return 0
        r = subprocess.run(cmd, cwd=str(depot))
        print(f"[VISION] pont termine, code {r.returncode}", flush=True)
        return r.returncode
    print("[VISION] plus d'images", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

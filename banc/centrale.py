"""Centrale T.A.R.S.-Med : un mot entendu -> un objet tendu.

Elle relie les trois poles sans qu'aucun ne connaisse les autres :

    micro (ou clavier)  ->  quel objet la personne demande
    vision (facultatif) ->  cet objet est-il bien la, et dans quelle case
    api.py              ->  le bras va le chercher et le tend

Pourquoi la vision est facultative. Elle sait tres bien reconnaitre les
objets (0.90 sur le serum physiologique), mais son reperage de planche
exige des cases de couleur saturee et se fait piéger par une salle pleine
de gens en bleu. Or la case de chaque objet est deja connue, elle est dans
config.CASES. La vision n'a donc pas a nous dire OU, mais A CONFIRMER QUOI.
Si elle voit l'objet ET que sa planche est reperee, c'est sa case qui fait
foi ; sinon on prend celle de la configuration, en le disant.

    python3 centrale.py --serveur --vue        # ecoute les machines de perception
    python3 centrale.py --mot ciseaux --vue
    python3 centrale.py --clavier --vue
    python3 centrale.py --clavier --vue --vision ~/visual-recognition --source 0
    python3 centrale.py --micro --vue --vision ~/visual-recognition --source 0

Le pole voix n'a pas besoin de ce fichier pour s'y brancher : il appelle
`traiter("passe-moi les ciseaux")` et recoit le meme dictionnaire que
api.saisir_case.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
import unicodedata
from typing import Any

import api as _api
import plan_image as _plan
import prendre as _pr

# Mot entendu -> nom de l'objet tel que le banc le connait (config.CASES).
# Plusieurs formulations par objet : la reconnaissance vocale rend rarement
# le mot exact, et une infirmiere ne dit pas "serum_phy".
# Le pole voix tourne sur un modele vosk ANGLAIS et ne connait que cinq
# etiquettes : syringe, bandage, cissors (orthographie ainsi chez eux),
# saline solution, surgical tape. On accepte ces cinq-la, leurs variantes
# francaises, et les deux objets que la voix ne sait pas encore demander
# (doliprane, rouleau) pour les essais au clavier.
VOCABULAIRE: dict[str, tuple[str, ...]] = {
    # Les formes bizarres sont ce que vosk rend vraiment : relevees sur
    # les essais du 3 decembre. En ajouter dans variantes.json.
    "seringue": ("syringe", "seringue", "piqure", "injection", "sewage", "syringes"),
    "ciseaux": ("cissors", "scissors", "ciseaux", "ciseau", "series", "caesars",
                "sisters", "the sisters"),
    "serum_phy": ("saline solution", "saline", "serum physiologique", "serum", "physiologique"),
    "gaz": ("bandage", "compresse", "compresses", "pansement", "gaz"),
    "pansement_thoracique": ("surgical tape", "micropore", "sparadrap", "thoracique",
                             "pansement thoracique"),
    "doliprane": ("paracetamol", "doliprane", "antidouleur", "cachet"),
    "rouleau": ("adhesive refill", "rouleau", "bande", "recharge"),
    "gants": ("gloves", "gants", "gant"),
}

# Nom du banc -> classe YOLO, l'inverse de YOLO_VERS_BANC, pour retrouver
# dans les detections l'objet que la personne a demande.
BANC_VERS_YOLO: dict[str, str] = {}

# Classe YOLO -> nom du banc. Sert a relier ce que la vision voit a ce que
# le plateau declare. Un desaccord est signale, jamais bloquant.
YOLO_VERS_BANC: dict[str, str] = {
    "syringe": "seringue",
    "scissors": "ciseaux",
    "paracetamol": "doliprane",
    "saline_solution": "serum_phy",
    "bandage": "gaz",
    "surgical_tape": "pansement_thoracique",
    "adhesive_refill": "rouleau",
}

# Mots qui declenchent la case virtuelle : lever le bras tendu devant, sans
# aller au plateau, pour y accrocher une poche.
PERFUSION: tuple[str, ...] = ("infusion", "perfusion", "poche", "perf", "goutte a goutte")

# Le pole voix a trois commandes : give_me, infusion, error. Un materiel
# n'est servi que s'il est precede de l'activation : sans elle, une
# conversation autour du robot suffirait a lancer un bras. `error` annule.
ACTIVATION: tuple[str, ...] = ("give me", "gimme", "give", "donne moi", "passe moi",
                               "apporte", "il me faut")
ANNULATION: tuple[str, ...] = ("error", "cancel", "annule", "erreur")


BANC_VERS_YOLO.update({v: k for k, v in YOLO_VERS_BANC.items()})


def plateau_vers_monde() -> tuple[float, float, float]:
    """Decalage plateau -> monde, lu sur la scene et non code en dur.

    Les 9 sites de compartiment donnent la correspondance exacte entre les
    centres de cases de cases.json et leur position dans la scene. Si le
    pole modelisation deplace le plateau, ceci suit sans retouche.
    """
    import json
    import mujoco  # type: ignore
    import tars as T  # type: ignore
    d = json.loads((pathlib.Path(__file__).resolve().parent / "cases.json")
                   .read_text(encoding="utf-8"))["cases"]
    dx: list[float] = []
    dy: list[float] = []
    dz: list[float] = []
    for e in d.values():
        s = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_SITE, str(e["site"]))
        if s < 0:
            continue
        w = T.D.site_xpos[s]
        dx.append(float(w[0]) - float(e["centre_plateau"][0]))
        dy.append(float(w[1]) - float(e["centre_plateau"][1]))
        dz.append(float(w[2]))
    if not dx:
        raise RuntimeError("aucun site de compartiment dans la scene")
    n = float(len(dx))
    return sum(dx) / n, sum(dy) / n, sum(dz) / n


def _sans_accent(s: str) -> str:
    """Minuscules sans accents : la reconnaissance vocale est inconstante dessus."""
    n = unicodedata.normalize("NFD", str(s).lower())
    return "".join(c for c in n if unicodedata.category(c) != "Mn")


def _mots(p: str) -> list[str]:
    """Mots d'une phrase, ponctuation retiree."""
    return [m for m in "".join(c if c.isalnum() else " " for c in p).split() if m]


def _phonetique(a: str, b: str) -> bool:
    """Deux chaines sonnent-elles pareil (double metaphone) ?

    « syringe » transcrit « sewage » ne se rattrape pas a la lettre pres,
    mais souvent au son. C'est la methode du pole voix.
    """
    try:
        from metaphone import doublemetaphone  # type: ignore
    except ImportError:
        return False
    ca, cb = doublemetaphone(a), doublemetaphone(b)
    return bool({c for c in ca if c} & {c for c in cb if c})


def _ressemble(texte: str, mots_cles: tuple[str, ...], seuil: int = 80) -> tuple[int, str] | None:
    """Meilleure correspondance approchee d'un vocabulaire dans une phrase.

    Vosk rend rarement le mot exact : « the series » pour « scissors »,
    « to sewage » pour « syringe ». On compare donc par distance d'edition
    puis par le son, comme le fait le pole voix.

    Deux garde-fous, appris a nos depens : la formulation ne compte comme
    presente que si elle apparait en MOTS ENTIERS (sans quoi « me » est
    contenu dans « pansement » et « to » dans « stop »), et les fragments
    de moins de quatre lettres ne sont jamais compares de facon approchee,
    parce qu'ils ressemblent a tout.
    """
    try:
        from rapidfuzz import fuzz  # type: ignore
    except ImportError:
        fuzz = None
    ws: list[str] = _mots(texte)
    plein: str = " " + " ".join(ws) + " "
    bouts: list[str] = [w for w in ws if len(w) >= 4]
    bouts += [" ".join(ws[i:i + 2]) for i in range(len(ws) - 1)]
    best: tuple[int, str] | None = None
    for cle in mots_cles:
        c: str = _sans_accent(cle)
        score: int = 0
        if f" {c} " in plein:
            score = 100
        elif len(c) >= 4 and fuzz is not None:
            for bout in bouts:
                r: int = int(fuzz.ratio(bout, c))
                if r < seuil and len(bout) >= 5 and _phonetique(bout, c):
                    r = seuil
                score = max(score, r)
        if score >= seuil and (best is None or score > best[0]):
            best = (score, cle)
    return best


# Etiquettes du pole voix -> noms du banc. Leur VOCABULAIRE est
# ["syringe", "bandage", "cissors", "saline solution", "surgical tape"] et
# leurs commandes sont give_me, infusion, error.
ETIQUETTES_VOIX: dict[str, str] = {
    "syringe": "seringue",
    "bandage": "gaz",
    "cissors": "ciseaux",
    "scissors": "ciseaux",
    "saline solution": "serum_phy",
    "saline_solution": "serum_phy",
    "surgical tape": "pansement_thoracique",
    "surgical_tape": "pansement_thoracique",
}


def charger_variantes() -> None:
    """Ajoute au vocabulaire les transcriptions reellement entendues.

    Vosk se trompe toujours de la meme facon sur les memes mots : il rend
    « sewage » pour syringe, « series » pour scissors. Plutot que d'esperer
    que la ressemblance les rattrape, on note ce qu'il dit vraiment. C'est
    la methode du pole voix, qui construit ses variantes depuis son jeu
    d'enregistrements.

    Le fichier variantes.json, a cote de ce script, permet d'en ajouter
    pendant la demonstration sans toucher au code :

        {"ciseaux": ["the series", "caesars"], "seringue": ["sewage"]}
    """
    import json
    ici = pathlib.Path(__file__).resolve().parent
    n: int = 0
    global ACTIVATION, ANNULATION, PERFUSION
    for f in (ici / "transcriptions.json", ici / "variantes.json"):
        # transcriptions.json est le fichier produit par le pole voix : il
        # garde, pour chaque etiquette de leur dataset, ce que vosk a
        # reellement transcrit de leurs enregistrements. C'est la meilleure
        # source possible, puisqu'elle vient de vraies voix sur ce materiel.
        if not f.exists():
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[CENTRALE] {f.name} illisible : {e}", flush=True)
            continue
        if not isinstance(d, dict):
            continue
        for cle, mots in d.items():
            if isinstance(mots, dict):          # {fichier: transcription}
                mots = list(mots.values())
            if isinstance(mots, str):
                mots = [mots]
            if not isinstance(mots, list):
                continue
            propres = tuple(str(m).strip().lower() for m in mots if str(m).strip())
            k = str(cle).strip().lower()
            if k in ("give_me", "give me"):
                ACTIVATION = ACTIVATION + tuple(m for m in propres if m not in ACTIVATION)
                n += len(propres)
                continue
            if k in ("error", "erreur"):
                ANNULATION = ANNULATION + tuple(m for m in propres if m not in ANNULATION)
                n += len(propres)
                continue
            if k in ("infusion", "perfusion"):
                PERFUSION = PERFUSION + tuple(m for m in propres if m not in PERFUSION)
                n += len(propres)
                continue
            nom = ETIQUETTES_VOIX.get(k, k)
            if nom in VOCABULAIRE:
                ajout = tuple(m for m in propres if m not in VOCABULAIRE[nom])
                VOCABULAIRE[nom] = VOCABULAIRE[nom] + ajout
                n += len(ajout)
        print(f"[CENTRALE] variantes lues dans {f.name}", flush=True)
    if n:
        print(f"[CENTRALE] {n} formulation(s) entendue(s) ajoutee(s) au vocabulaire",
              flush=True)


def comprendre(phrase: str, activation: bool = True) -> str | None:
    """Objet demande dans une phrase, "perfusion", "annule", ou None.

    On cherche la formulation la plus longue d'abord : "pansement thoracique"
    doit gagner contre "pansement", qui designe un autre objet.

    Avec `activation`, un materiel n'est rendu que si la phrase contient
    aussi le mot d'activation du pole voix ("give me"). `infusion` et
    `error` sont des commandes a part entiere et s'en passent.
    """
    p: str = _sans_accent(phrase)
    if _ressemble(p, ANNULATION, 88) is not None:
        return "annule"
    if _ressemble(p, PERFUSION, 85) is not None:
        return "perfusion"
    # Le meilleur score gagne, toutes references confondues : « surgical
    # tape » doit battre « tape » seul, et un mot mal transcrit doit aller
    # a la reference dont il est le plus proche, pas a la premiere venue.
    best: tuple[int, str] | None = None
    for nom, mots in VOCABULAIRE.items():
        r = _ressemble(p, mots)
        if r is not None and (best is None or r[0] > best[0]):
            best = (r[0], nom)
    if best is None:
        return None
    if activation and _ressemble(p, ACTIVATION, 85) is None:
        return None
    return best[1]


def detection_de(nom: str, metas: list[dict[str, Any]] | None,
                 conf: float) -> dict[str, Any] | None:
    """La detection correspondant a l'objet demande, ou None."""
    classe: str | None = BANC_VERS_YOLO.get(nom)
    if not metas or classe is None:
        return None
    vues = [m for m in metas
            if m.get("vu") and str(m.get("objet")) == classe
            and float(m.get("conf", 0.0)) >= conf]
    return max(vues, key=lambda m: float(m.get("conf", 0.0))) if vues else None


def ou_exactement(nom: str, m: dict[str, Any] | None,
                  H: Any) -> tuple[Any, float | None, int | None, str]:
    """Ou saisir l'objet : point en metres, lacet, case d'approche, origine.

    Avec la vision ET l'homographie reglee, on rend le point mesure et le
    lacet de l'objet : il peut etre pose n'importe ou, de travers, et le
    bras ira dessus. Sans l'un des deux, on retombe sur la case nominale de
    config.CASES, ce qui reste juste tant que personne n'a rien deplace.
    """
    par_config: int | None = next((c for c, n in _api.cases().items() if n == nom), None)
    if m is None or H is None:
        return None, None, par_config, ("configuration" if m is None
                                        else "configuration (homographie non reglee)")
    xp, yp = _plan.point(H, float(m["x"]), float(m["y"]))
    lacet: float = _plan.lacet(H, float(m["x"]), float(m["y"]), float(m.get("angle") or 0.0))
    case: int = _plan.case_la_plus_proche(xp, yp)
    dx, dy, dz = plateau_vers_monde()
    return (xp + dx, yp + dy, dz), lacet, case, f"vision (conf {m.get('conf')})"


_ARME: list[float] = [0.0]      # instant de la derniere activation entendue
TENUE_ACTIVATION: float = 8.0   # secondes pendant lesquelles elle reste valable


def traiter(phrase: str, metas: list[dict[str, Any]] | None = None,
            H: Any = None, vue: bool = False, conf: float = 0.6,
            activation: bool = True, centre_case: bool = False) -> dict[str, Any]:
    """Un mot entendu -> le geste. C'est le point d'entree du pole voix.

    Rend le dictionnaire de api.saisir_case, plus `compris`, `case_depuis`
    et, en cas de refus, `etat` valant "mot_inconnu" ou "objet_inconnu".
    """
    # Vosk decoupe souvent « give me the scissors » en « give me » puis
    # « the scissors » : on retient l'activation quelques secondes au lieu
    # d'exiger les deux dans la meme phrase.
    if activation and _ressemble(_sans_accent(phrase), ACTIVATION, 85) is not None:
        _ARME[0] = time.monotonic()
    arme: bool = (time.monotonic() - _ARME[0]) < TENUE_ACTIVATION
    nom: str | None = comprendre(phrase, activation and not arme)
    if nom is not None and nom not in ("annule", "perfusion"):
        _ARME[0] = 0.0
    if nom == "annule":
        _ARME[0] = 0.0
        return {"etat": "annule", "compris": "error", "phrase": phrase, "tenu": False}
    if nom is None:
        return {"etat": "mot_inconnu", "compris": None, "phrase": phrase, "tenu": False}
    if nom == "perfusion":
        r = dict(_api.porter(vue=vue))
        r.update(compris="perfusion", case_depuis="case virtuelle")
        return r
    m = detection_de(nom, metas, conf)
    if m is not None and H is not None and not centre_case:
        return _saisir_pose_vue(phrase, nom, m, H, vue)
    # Repli, ou --centre-case : la case de l'objet, visee en son centre.
    _pos, _lacet, case, depuis = ou_exactement(nom, m, H)
    if case is None:
        return {"etat": "objet_inconnu", "compris": nom, "phrase": phrase, "tenu": False}
    pourquoi = ("" if centre_case or m is None and H is None else
                " ; objet non vu" if m is None else " ; homographie non reglee")
    print(f"[CENTRALE] « {phrase} » -> {nom}, case {case} ({depuis}), "
          f"visee au centre de la case{pourquoi}", flush=True)
    r = dict(_api.saisir_case(case, vue=vue))
    r.update(compris=nom, case_depuis=depuis, lacet=None)
    return r


def _saisir_pose_vue(phrase: str, nom: str, m: dict[str, Any], H: Any,
                     vue: bool) -> dict[str, Any]:
    """L'objet de la scene va a la pose vue, puis la pince va le chercher la.

    Pixels -> metres du plateau par l'homographie, axe vu -> axe plateau,
    puis jumeau.saisir_pose : objet deplace, point de prise transporte avec
    lui, mors perpendiculaires a son axe dans la limite de ce que la case
    laisse passer.
    """
    import jumeau as _J
    x, y = float(m["x"]), float(m["y"])
    xp, yp = _plan.point(H, x, y)
    dx, dy = _J.decalage_plateau()
    psi = None
    if m.get("angle") is not None:
        psi = _J._pliage(_plan.lacet(H, x, y, float(m["angle"])))
    r = dict(_J.saisir_pose(nom, (xp + dx, yp + dy), psi, vue=vue))
    lignes = [f"[CENTRALE] « {phrase} » -> {nom} vu en ({xp:+.3f}, {yp:+.3f}) m plateau"
              + (f", axe {psi:+.1f} deg" if psi is not None else "")
              + f" (conf {m.get('conf')})"]
    if r.get("isotrope"):
        lignes.append("           objet isotrope dans la scene : deplace, pas tourne")
    else:
        t = (f"           objet tourne de {r['dpsi']:+.1f} deg"
             + (f" (demande {r['dpsi_voulu']:+.1f}, reduit pour ne pas traverser la paroi)"
                if abs(r["dpsi"] - r["dpsi_voulu"]) > 0.5 else ""))
        t += (f", mors {r['mors']:+.1f} deg"
              + (f" (perpendiculaire {r['mors_voulu']:+.1f}, limite par la case)"
                 if r.get("mors_borne") else " (perpendiculaire)"))
        lignes.append(t)
    if r.get("recale_mm", 0.0) > 0.5:
        lignes.append(f"           objet rentre de {r['recale_mm']:.0f} mm dans sa case : "
                      f"la pose vue traversait une paroi de la scene")
    lignes.append(f"           approche par la case {r.get('case')}")
    print("\n".join(lignes), flush=True)
    r.update(compris=nom, case_depuis=f"vision (conf {m.get('conf')})", lacet=psi)
    return r


def choisir_micro(sd: Any, demande: str | None) -> int | None:
    """Numero du micro, par nom ou par numero, avec un defaut raisonnable.

    Les numeros changent des qu'on branche une webcam : s'y fier casse la
    commande d'un essai a l'autre. On accepte donc aussi un morceau de nom,
    et sans rien on prend « pipewire » s'il existe, qui reechantillonne et
    accepte a peu pres tout.
    """
    liste = sd.query_devices()
    entrees = [(i, d) for i, d in enumerate(liste) if int(d["max_input_channels"]) > 0]
    if not entrees:
        raise RuntimeError("aucun peripherique d'entree sur cette machine")
    if demande is not None and str(demande).strip() != "":
        d = str(demande).strip()
        if d.isdigit():
            i = int(d)
            if 0 <= i < len(liste) and int(liste[i]["max_input_channels"]) > 0:
                return i
            dispo = ", ".join(f"{j}:{e['name']}" for j, e in entrees)
            raise RuntimeError(f"le peripherique {i} n'a pas d'entree. Entrees : {dispo}")
        for i, e in entrees:
            if d.lower() in str(e["name"]).lower():
                return i
        dispo = ", ".join(f"{j}:{e['name']}" for j, e in entrees)
        raise RuntimeError(f"aucune entree ne contient « {d} ». Entrees : {dispo}")
    for i, e in entrees:
        if "pipewire" in str(e["name"]).lower():
            return i
    return None


def freq_micro(info: Any, voulue: int = 16000) -> int:
    """Frequence a demander au peripherique.

    Vosk veut du 16 kHz, mais un codec en acces materiel direct ne sait
    souvent faire que 44100 ou 48000 : demander 16000 echoue alors avec
    « Invalid sample rate ». On prend donc la frequence native et on
    rééchantillonne nous-memes.
    """
    sr = int(round(float(info.get("default_samplerate", voulue))))
    return sr if sr > 0 else voulue


def vers_16k(ech: Any, sr: int) -> Any:
    """Ramene un signal mono a 16 kHz, en entiers 16 bits.

    Interpolation lineaire : suffisante pour de la parole commandee, et
    sans dependance supplementaire.
    """
    import numpy as _np
    x = _np.asarray(ech, dtype=_np.float32).reshape(-1)
    if sr == 16000 or x.size == 0:
        return x.astype(_np.int16)
    n = int(round(x.size * 16000.0 / float(sr)))
    if n <= 0:
        return _np.zeros(0, dtype=_np.int16)
    y = _np.interp(_np.linspace(0.0, x.size - 1.0, n), _np.arange(x.size), x)
    return _np.clip(y, -32768, 32767).astype(_np.int16)


def accelerer(facteur: float) -> None:
    """Accelere l'affichage du geste, sans toucher a la physique.

    `CorpsMujoco.pas` dort 2 ms a chaque pas de simulation quand le viewer
    est ouvert. Un geste faisant plusieurs milliers de pas, c'est cette
    attente qui fait toute la lenteur, pas le calcul. On la raccourcit et
    on ne redessine qu'une image sur quelques-unes : le mouvement est le
    meme au pas pres, seule sa duree a l'ecran change. Reduire plutot le
    nombre de pas accelererait le bras pour de vrai, et ferait glisser les
    objets.
    """
    if facteur <= 1.0:
        return
    import mujoco  # type: ignore
    import pilote_corps as _pc  # type: ignore
    pause: float = 0.002 / float(facteur)
    saut: int = max(1, int(facteur // 2))

    def pas(self: Any, k: int = 1) -> None:
        for _ in range(k):
            mujoco.mj_step(self.m, self.d)
            if self.v is not None:
                self._n = getattr(self, "_n", 0) + 1
                if self._n % saut == 0:
                    self.v.sync()
                    time.sleep(pause)

    _pc.CorpsMujoco.pas = pas
    print(f"[CENTRALE] affichage accelere {facteur:g} fois "
          f"(pause {pause * 1000:.2f} ms, une image sur {saut})", flush=True)


def _dire(r: dict[str, Any]) -> None:
    """Resume d'un geste, en une ligne."""
    if r.get("etat") == "annule":
        print("[CENTRALE] annulation entendue, je ne fais rien", flush=True)
        return
    if r.get("etat") == "mot_inconnu":
        print(f"[CENTRALE] rien de connu dans « {r['phrase']} ». "
              f"Objets : {', '.join(sorted(VOCABULAIRE))}, ou perfusion.", flush=True)
        return
    if r.get("etat") == "objet_inconnu":
        print(f"[CENTRALE] {r['compris']} n'est dans aucune case du plateau.", flush=True)
        return
    etat: str = str(r.get("etat"))
    print(f"[CENTRALE] {r.get('compris')} : {etat}"
          + (f", tenu={r.get('tenu')}" if "tenu" in r else "")
          + (f", levee {r['levee_mm']:.1f} mm" if r.get("levee_mm") is not None else "")
          + (f", lacet {r['lacet']:+.1f} deg" if r.get("lacet") is not None else ""),
          flush=True)


def lire_rogne(spec: Any) -> tuple[float, float, float, float] | None:
    """Analyse "x1,y1,x2,y2" : fractions de l'image si <= 1, sinon pixels."""
    if not spec:
        return None
    v = [float(x) for x in str(spec).replace(" ", "").split(",")]
    if len(v) != 4:
        raise ValueError("--rogne attend x1,y1,x2,y2")
    return (v[0], v[1], v[2], v[3])


def rogner(img: Any, r: tuple[float, float, float, float] | None) -> Any:
    """Decoupe un rectangle fixe de l'image, ou la rend telle quelle."""
    if r is None:
        return img
    h, w = img.shape[:2]
    x1, y1, x2, y2 = r
    if max(r) <= 1.0:
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 - x1 < 32 or y2 - y1 < 32:
        raise ValueError(f"--rogne donne un rectangle trop petit : {x2 - x1}x{y2 - y1}")
    return img[y1:y2, x1:x2]


class _Yeux:
    """La vision, si elle est branchee. Sinon un objet qui ne voit rien."""

    def __init__(self, chemin: str | None, source: str, depot: pathlib.Path,
                 rogne: Any = None) -> None:
        self.pipe = None
        self.flux = None
        if not chemin:
            return
        v: pathlib.Path = pathlib.Path(chemin).expanduser().resolve()
        sys.path.insert(0, str(v))
        # La camera est ouverte ici, avec leur propre lecteur de sources :
        # la centrale ne depend ainsi d'aucun autre de nos fichiers et ne
        # peut plus tomber sur une version decalee de l'un d'eux.
        from medvision import Pipeline  # type: ignore
        from medvision.camera import open_source  # type: ignore
        # auto_calibrate=False : on n'utilise pas leur reperage de planche,
        # qui cherche des cases de couleur saturee et se fait piéger par une
        # salle pleine de gens en bleu. La position vient de l'homographie.
        self.pipe = Pipeline(auto_calibrate=False)
        self.rogne = rogne
        self.flux = (img for _nom, img in open_source(str(source)))
        self.derniere = None
        self.source = source
        print(f"[CENTRALE] vision branchee sur la source {source}, "
              f"{'GPU' if self.pipe.device == 0 else 'CPU'}", flush=True)

    def regarder(self) -> tuple[list[dict[str, Any]] | None, bool]:
        """Detections de l'image courante, et si leur planche est reperee.

        Une source fixe (photo, dossier, video) finit par s'epuiser, alors
        qu'une commande vocale peut arriver a tout moment : on garde alors
        la derniere image au lieu de s'arreter. Un flux, lui, ne s'epuise
        pas et donne toujours l'image du moment.
        """
        if self.pipe is None or self.flux is None:
            return None, False
        try:
            self.derniere = next(self.flux)
        except StopIteration:
            if self.derniere is None:
                print("[CENTRALE] la source ne donne aucune image", flush=True)
                return None, False
            print("[CENTRALE] source epuisee, je garde la derniere image", flush=True)
        # Les objets sont suivis d'une image a l'autre : sur une source fixe
        # il faut repartir propre, sinon un objet vu sur la photo precedente
        # reste "vu" pendant quelques tours.
        if not str(self.source).isdigit() and self.source not in ("rs", "tele"):
            self.pipe.reset()
        return (self.pipe.process(rogner(self.derniere, getattr(self, "rogne", None))),
                bool(self.pipe.board.ok))


def _json_propre(o: Any) -> Any:
    """numpy et consorts ne passent pas dans json : on les ramene au simple."""
    if isinstance(o, dict):
        return {str(k): _json_propre(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_propre(v) for v in o]
    if isinstance(o, (bool, str)) or o is None:
        return o
    if hasattr(o, "item"):
        try:
            return o.item()
        except (ValueError, AttributeError):
            return str(o)
    if isinstance(o, (int, float)):
        return o
    return str(o)


def servir(port: int, H: Any, vue: bool, conf: float, activation: bool = True,
           centre_case: bool = False) -> int:
    """Ecoute les machines de perception et joue ce qu'elles demandent.

    Une ligne de JSON par demande : {"phrase": "...", "metas": [...]}, ou
    metas est ce que la vision voit, en pixels. Reponse : une ligne de JSON,
    le resultat du geste. Un seul client a la fois, volontairement : il n'y
    a qu'un robot, et deux gestes simultanes n'ont pas de sens.
    """
    import json as _json
    import socket

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(4)
    print(f"[CENTRALE] serveur en ecoute sur le port {port} ; "
          f"les clients de perception peuvent se connecter", flush=True)
    while True:
        try:
            conn, adr = srv.accept()
        except KeyboardInterrupt:
            print("[CENTRALE] arret", flush=True)
            return 0
        print(f"[CENTRALE] client {adr[0]}", flush=True)
        reste: bytes = b""
        with conn:
            while True:
                try:
                    bloc = conn.recv(65536)
                except OSError:
                    break
                if not bloc:
                    break
                reste += bloc
                while b"\n" in reste:
                    ligne, reste = reste.split(b"\n", 1)
                    if not ligne.strip():
                        continue
                    try:
                        d = _json.loads(ligne.decode("utf-8"))
                        r = traiter(str(d.get("phrase", "")), d.get("metas"), H,
                                    vue=vue, conf=conf, activation=activation,
                                    centre_case=centre_case)
                    except Exception as e:
                        r = {"etat": "erreur", "detail": str(e)}
                        print(f"[CENTRALE] erreur : {e}", flush=True)
                    _dire(r)
                    try:
                        conn.sendall((_json.dumps(_json_propre(r)) + "\n").encode("utf-8"))
                    except OSError:
                        break
        print(f"[CENTRALE] client {adr[0]} parti", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mot", default=None, help="Traiter une phrase et sortir")
    p.add_argument("--clavier", action="store_true", help="Lire les phrases au clavier")
    p.add_argument("--micro", action="store_true", help="Ecouter le micro (vosk)")
    p.add_argument("--sans-activation", action="store_true",
                   help="Ne pas exiger « give me » devant un materiel. Implicite au clavier")
    p.add_argument("--avec-activation", action="store_true",
                   help="Exiger « give me » meme au clavier")
    p.add_argument("--test-micro", type=float, default=0.0,
                   help="Enregistrer N secondes et afficher le niveau, sans vosk")
    p.add_argument("--peripherique", default=None,
                   help="Micro, par numero ou par un morceau de son nom (ex. pipewire). "
                        "Sans rien : pipewire s'il existe. Les numeros changent quand on "
                        "branche une camera, le nom est plus sur")
    p.add_argument("--modele-voix", default="modele-voix", help="Dossier du modele vosk")
    p.add_argument("--vision", default=None, help="Clone de visual-recognition (sinon : sans vision)")
    p.add_argument("--source", default="0", help="Camera de la vision : 0, rs, tele, une video")
    p.add_argument("--vitesse", type=float, default=4.0,
                   help="Facteur d'acceleration de l'AFFICHAGE avec --vue. 1 = vitesse "
                        "d'origine. La physique et le geste sont inchanges")
    p.add_argument("--centre-case", action="store_true",
                   help="Ancien comportement : viser le centre de la case de l'objet, "
                        "sans le deplacer ni tenir compte de son orientation")
    p.add_argument("--rogne", default=None, help="Recadrage de la vision : x1,y1,x2,y2")
    p.add_argument("--conf", type=float, default=0.6, help="Confiance minimale d'une detection")
    p.add_argument("--serveur", action="store_true",
                   help="Ecouter les machines de perception au lieu du micro local")
    p.add_argument("--port", type=int, default=5005, help="Port du serveur")
    p.add_argument("--vue", action="store_true", help="Ouvrir le viewer MuJoCo")
    a = p.parse_args()

    charger_variantes()
    if a.vue:
        accelerer(float(a.vitesse))
    # L'activation protege du bruit ambiant capte par le micro. Au clavier
    # il n'y a pas de bruit : taper le mot EST l'acte volontaire, exiger
    # « give me » n'y ajoute rien et ne fait que gener les essais.
    if (a.clavier or a.mot) and not a.micro and not a.avec_activation:
        a.sans_activation = True
    depot: pathlib.Path = pathlib.Path(__file__).resolve().parent
    rogne = lire_rogne(a.rogne)
    yeux = _Yeux(a.vision, str(a.source), depot, rogne)

    print(f"[CENTRALE] plateau : "
          + ", ".join(f"{c}:{n}" for c, n in sorted(_api.cases().items())), flush=True)

    boite_H: list[Any] = [_plan.charger()]
    H = boite_H[0]
    print("[CENTRALE] homographie : "
          + ("reglee, saisie a la pose vue" if H is not None
             else "non reglee, saisie au centre de la case (voir plan_image.py)"), flush=True)

    def un_tour(phrase: str) -> None:
        neuf, change = _plan.charger_si_change(boite_H[0])
        if change:
            boite_H[0] = neuf
            print("[CENTRALE] calibration rechargee : plan_image.json a change",
                  flush=True)
        metas, _ok = yeux.regarder()
        _dire(traiter(phrase, metas, boite_H[0], vue=bool(a.vue), conf=float(a.conf),
                      activation=not bool(a.sans_activation),
                      centre_case=bool(a.centre_case)))

    if a.serveur:
        return servir(int(a.port), boite_H[0], bool(a.vue), float(a.conf),
                      not bool(a.sans_activation), bool(a.centre_case))

    if a.mot:
        un_tour(str(a.mot))
        return 0

    if a.test_micro > 0.0:
        import numpy as _np
        import sounddevice as sd  # type: ignore
        try:
            dev = choisir_micro(sd, a.peripherique)
        except RuntimeError as e:
            print(f"[CENTRALE] {e}", flush=True)
            return 2
        info = sd.query_devices(dev, "input")
        sr = freq_micro(info)
        print(f"[CENTRALE] test de {a.test_micro:.0f} s sur « {info['name']} » "
              f"a {sr} Hz. Parle.", flush=True)
        try:
            ech = sd.rec(int(float(a.test_micro) * sr), samplerate=sr, channels=1,
                         dtype="int16", device=dev)
            sd.wait()
        except Exception as e:
            print(f"[CENTRALE] ce peripherique refuse : {e}", flush=True)
            print("[CENTRALE] essaie un autre --peripherique, ou sans l'option du tout.",
                  flush=True)
            return 1
        x = ech.astype(_np.float32) / 32768.0
        rms, crete = float(_np.sqrt((x ** 2).mean())), float(_np.abs(x).max())
        print(f"[CENTRALE] niveau moyen {rms:.4f}, crete {crete:.4f}", flush=True)
        if crete < 0.005:
            print("[CENTRALE] silence : mauvais peripherique, entree coupee, "
                  "ou micro debranche. Essaie un autre --peripherique.", flush=True)
        elif rms < 0.01:
            print("[CENTRALE] tres faible : parle plus pres, ou monte le gain "
                  "d'entree.", flush=True)
        else:
            print("[CENTRALE] niveau correct, le micro fonctionne.", flush=True)
        return 0

    if a.micro:
        import json
        import numpy as _np
        import sounddevice as sd  # type: ignore
        from vosk import KaldiRecognizer, Model, SetLogLevel  # type: ignore
        SetLogLevel(-1)   # leurs journaux de chargement noient nos lignes

        try:
            dev = choisir_micro(sd, a.peripherique)
        except RuntimeError as e:
            print(f"[CENTRALE] {e}", flush=True)
            return 2
        info = sd.query_devices(dev, "input")
        sr: int = freq_micro(info)
        print(f"[CENTRALE] micro : {info['name']} a {sr} Hz", flush=True)

        rec = KaldiRecognizer(Model(str(a.modele_voix)), 16000)
        rec.SetWords(False)
        print("[CENTRALE] j'ecoute. Dis « give me the syringe », « give me the "
              "scissors », « infusion ». « error » annule. Ctrl-C pour arreter.",
              flush=True)

        # Lecture BLOQUANTE, sans rappel ni file d'attente : c'est le chemin
        # que sd.rec emprunte, le seul verifie sur cette machine. Le mode a
        # rappel de RawInputStream n'y livre rien.
        n: int = max(1600, sr // 4)          # ~0.25 s
        partiel: str = ""
        fort: float = 0.0
        muet: int = 0
        with sd.InputStream(samplerate=sr, channels=1, dtype="int16",
                            device=dev, blocksize=n) as flux_audio:
            while True:
                ech, trop = flux_audio.read(n)
                if trop:
                    print("\r[CENTRALE] depassement audio (sans gravite)", flush=True)
                brut = _np.asarray(ech, dtype=_np.int16).reshape(-1)
                niveau: float = (float(_np.sqrt((brut.astype(_np.float32) ** 2).mean()))
                                 / 32768.0 if brut.size else 0.0)
                fort = max(fort, niveau)
                if rec.AcceptWaveform(vers_16k(brut, sr).tobytes()):
                    phrase: str = str(json.loads(rec.Result()).get("text", "")).strip()
                    if phrase:
                        print(f"\r[CENTRALE] entendu : « {phrase} »" + " " * 25, flush=True)
                        un_tour(phrase)
                    elif fort > 0.01:
                        print(f"\r[CENTRALE] du son, mais rien d'intelligible "
                              f"(niveau {fort:.2f})" + " " * 10, flush=True)
                    partiel, fort, muet = "", 0.0, 0
                else:
                    p_ = str(json.loads(rec.PartialResult()).get("partial", "")).strip()
                    if p_ and p_ != partiel:
                        print(f"\r[CENTRALE] ... {p_}" + " " * 25, end="", flush=True)
                        partiel = p_
                    elif not p_:
                        muet += 1
                        if muet % 12 == 0:
                            print(f"\r[CENTRALE] silence, niveau {niveau:.3f}"
                                  + ("  (micro muet ?)" if niveau < 0.002 else "")
                                  + " " * 12, end="", flush=True)

    print("[CENTRALE] tape ce que la personne demande ; une ligne vide pour sortir", flush=True)
    while True:
        try:
            phrase = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not phrase:
            return 0
        un_tour(phrase)


if __name__ == "__main__":
    raise SystemExit(main())

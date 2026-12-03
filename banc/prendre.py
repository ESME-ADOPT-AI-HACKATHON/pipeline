"""prendre(case, prise) : point d'entree unique de la saisie.

    import prendre
    r = prendre.prendre(2, prendre.PRISES["flacon"])
    print(r["etat"])        # "ok" ou une cause d'echec explicite

    python3 prendre.py                 # les sept cases du banc
    python3 prendre.py 2 flacon --vue  # une case, un objet, avec le viewer

Signature
---------
`case` est un numero de compartiment, pas un objet. C'est la vision qui dit
quel objet est dans quelle case, et c'est le plateau qui dit ou est la case.
`prise` est la fiche de l'objet : diametre de prehension, demi hauteur,
hauteur de prise, marge, direction d'approche, roulis du poignet. Un
dictionnaire par reference d'objet, PRISES ci-dessous.

Pourquoi la pose vient du compartiment et pas de l'objet
--------------------------------------------------------
Le banc lisait jusqu'ici la position vraie de l'objet dans la scene MuJoCo.
Cette information n'existe pas sur le robot : il n'y a que la pose du
compartiment, connue par construction parce que le plateau est sangle au
torse, et la fiche de l'objet. Du code qui plannifie depuis la pose vraie
valide donc quelque chose qui ne tournera jamais mercredi.

`pose_case` reconstruit donc le centre de l'objet depuis le site du
compartiment et la demi hauteur declaree, exactement comme `build_scene.py`
place les objets. Verifie : l'ecart avec la position vraie est nul sur les
sept cases du banc, et les verdicts sont identiques. Le cout est que la
tolerance au mauvais placement d'un objet dans sa case est maintenant
mesurable, au lieu d'etre masquee.

Etats renvoyes
--------------
    ok                 objet en main
    case_inconnue      numero de case hors du plateau et de la ceinture
    hors_plage_main    diametre hors de ce que la main peut empoigner
    ik_inatteignable   le bras ne peut pas se placer, erreur en mm fournie
    pas_de_contact     trajectoire jouee, main vide a l'arrivee
    objet_perdu        contact mais objet renverse ou retombe (mesure de banc)

Chaque etape sort une cause, jamais un simple faux : la machine a etats doit
pouvoir dire a l'operateur ce qui a rate.
"""
from dataclasses import dataclass, asdict
import json
import pathlib
import sys
import numpy as np
import mujoco
import tars as T
import build_scene as B
import config as C

# Enfoncement de l'objet dans un compartiment et jeu de pose, repris de
# build_scene.py. Si la geometrie du plateau change, c'est le seul couplage.
CREUX = 0.010
JEU = 0.001

SEUIL_IK = 0.010        # au-dela, la pose n'est pas atteinte
SEUIL_LEVEE = 0.025     # levee minimale pour parler de prise, en metres.
# 50 mm venait du banc lateral, ou h_levee valait 150 mm. Par le dessus la
# levee vaut TRANSIT moins la mi-hauteur de l'objet, soit 35 mm, et il
# suffit de degager les cloisons de 20 mm.
SEUIL_INCL = 25.0       # inclinaison maxi de l'objet en main, en degres

# Numero de case vers site. Les sites sont solidaires du plateau, donc leur
# pose est connue par construction en simulation comme sur le robot.
CASES = {k: f"comp_{k}" for k in C.CASES}

# Fiches des objets modelises, ecrites par fiches_objets.py depuis le depot
# thomas et la scene generee. Absent = toutes les cases gardent le cylindre de
# test de build_scene.py. Une case presente ici prend son diametre, son angle
# de mors et surtout son POINT de prise de la fiche : la seringue se saisit au
# milieu de son corps, 9 mm du centre de sa case, pas au centre.
_f = pathlib.Path(__file__).resolve().parent / "fiches_objets.json"
FICHES = json.loads(_f.read_text()) if _f.exists() else {}


@dataclass
class Prise:
    """Fiche de prise d'une reference d'objet. Tout ce que la saisie doit
    savoir de l'objet, et rien de ce que seule la simulation connait."""
    diam: float                 # diametre de prehension, m
    demi_h: float               # demi hauteur, m
    dzg: float = 0.0            # hauteur de prise au-dessus du centre, m
    marge: float = 0.0          # sans objet sur une pince parallele
    approche: str = "dessus"    # "dessus", "lateral" ou "epaule"
    roulis: float = 0.0         # roulis de la main autour de l'axe d'approche
    poche: tuple = None         # (dx, dy, dz), optionnel
    serrage: float = 0.0        # surplus de fermeture, 0 = valeur globale
    angle: float = 0.0          # angle des mors en degres, impose par la case
    ouv_pre: float = 0.0        # ouverture pendant la descente, m, 0 = diam+12mm


# Jeu laisse entre la face exterieure des mors et chaque paroi de la case.
GARDE_PAROI = getattr(C, "GARDE_PAROI", 0.001)
# Seuils de confort sur le jeu entre chaque mors et l'objet, en metres.
CONFORT = getattr(C, "CONFORT", dict(confortable=0.005, serre=0.002,
                                     au_poil=0.0005))


def centre_case(case):
    """Centre de la case en repere monde, a la keyframe."""
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    mujoco.mj_forward(T.M, T.D)
    return T.D.site_xpos[T.sid(f"comp_{case}")][:2].copy()


def ouverture_dispo(case, xy, angle):
    """Plus grande ouverture de pince qui tienne dans la case visee.

    L'empreinte des mors ouverts est un rectangle de (ouverture + hors-tout)
    selon la direction d'ouverture, sur l'epaisseur des mors en travers,
    centre sur le point de prise xy et tourne de `angle`. On cherche la plus
    grande ouverture pour laquelle ses quatre coins restent dans la case a
    GARDE_PAROI des parois. Exact pour un angle oblique et un point de prise
    decale du centre.

    Renvoie (ouverture en m, limite) ou limite vaut "case", "pince" ou
    "epaisseur" si meme pince fermee les mors ne tiennent pas en travers.
    """
    Q = C.PINCE
    c = C.CASES[case]
    W = c["u"][1] - c["u"][0]          # largeur laterale, selon y monde
    D = c["v"][1] - c["v"][0]          # profondeur, selon x monde
    cx, cy = centre_case(case)
    lo = np.array([cx - D / 2.0, cy - W / 2.0]) + GARDE_PAROI
    hi = np.array([cx + D / 2.0, cy + W / 2.0]) - GARDE_PAROI
    a = np.radians(angle)
    u = np.array([np.sin(a), np.cos(a)])   # direction d'ouverture, cf plan_prise
    b = np.array([-u[1], u[0]])
    e = Q["mors_epaisseur"] / 2.0
    p = np.asarray(xy, float)
    demi = np.inf
    for k in range(2):
        reste = min(hi[k] - p[k], p[k] - lo[k]) - e * abs(b[k])
        if reste < 0.0:
            return 0.0, "epaisseur"
        if abs(u[k]) > 1e-9:
            demi = min(demi, reste / abs(u[k]))
    ouv = 2.0 * demi - Q["mors_hors_tout"]
    if ouv >= Q["ouverture_max"]:
        return float(Q["ouverture_max"]), "pince"
    return float(max(0.0, ouv)), "case"


def marges(case):
    """Jeu disponible pour la prise d'une case, et son verdict."""
    nom = C.CASES[case]["nom"]
    pr = PRISES[nom]
    j = (pr.ouv_pre - pr.diam) / 2.0
    v = ("confortable" if j >= CONFORT["confortable"] else
         "serre" if j >= CONFORT["serre"] else
         "au poil" if j >= CONFORT["au_poil"] else "impossible")
    c = C.CASES[case]
    return dict(case=case, nom=nom, diam=pr.diam, ouv=pr.ouv_pre,
                limite=_LIMITE.get(nom, "?"), jeu=j, verdict=v,
                angle=pr.angle, modele=nom in FICHES,
                taille=(c["u"][1] - c["u"][0], c["v"][1] - c["v"][0]))


_LIMITE = {}


def prises_du_banc():
    """Fiche par case. Un objet modelise prend ses cotes de fiches_objets.json,
    une case sans objet modelise garde le cylindre de test de geom_case().
    Une seule source de verite dans les deux cas, pas deux jeux de valeurs qui
    derivent."""
    p = {}
    for k in sorted(C.CASES):
        nom = C.CASES[k]["nom"]
        _W, _D, _ouv, ang, dia, h = B.geom_case(k)
        fi = FICHES.get(nom)
        if fi is None:
            p[nom] = Prise(diam=dia, demi_h=h / 2.0, angle=ang)
        else:
            # serrage : None = valeur globale PRISE["serrage"], une valeur
            # minuscule = ne pas serrer du tout, pour un objet mou deja pince.
            # dzg remonte le TCP pour que le bout des mors rase le fond de la
            # case au lieu de le traverser : les objets modelises sont plats et
            # les mors descendent 33 mm sous le TCP.
            p[nom] = Prise(diam=fi["diam"], demi_h=fi["demi_h"],
                           dzg=fi["dzg"], angle=fi["angle"],
                           # config.SERRAGE passe devant la fiche : un
                           # objet mou en vrai est rigide ici, et sans
                           # serrage il n'y a aucune force pour le tenir.
                           serrage=getattr(C, "SERRAGE", {}).get(
                               nom, fi["serrage"] or 0.0),
)
        # Pre-ouverture : la plus grande qui tienne dans LA case visee, autour
        # du vrai point de prise. Meme regle pour un objet modelise et pour un
        # cylindre de test.
        xy = np.array(fi["pos"][:2]) if fi is not None else centre_case(k)
        p[nom].ouv_pre, _LIMITE[nom] = ouverture_dispo(k, xy, p[nom].angle)
    return p


PRISES = prises_du_banc()

# Case ou se trouve chaque objet, pour les essais. En vrai c'est la vision
# qui fournit ce lien.
CASE_DE = {C.CASES[k]["nom"]: k for k in C.CASES}


def pose_case(case, prise):
    """Centre nominal de l'objet dans la case, en repere monde. None si la case
    n'existe pas. Aucune lecture de la pose vraie de l'objet."""
    nom = CASES.get(case)
    if nom is None:
        return None
    s = T.sid(nom)
    if s < 0:
        return None
    fi = FICHES.get(C.CASES[case]["nom"]) if case in C.CASES else None
    if fi is not None:
        # Point de prise releve sur le site {nom}_prise de la scene generee,
        # donc deja place et oriente comme l'objet. Rien a reconstruire.
        return np.array(fi["pos"], float)
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    mujoco.mj_forward(T.M, T.D)
    p = T.D.site_xpos[s].copy()
    creux = CREUX if nom.startswith("comp") else 0.0
    return np.array([p[0], p[1], p[2] - creux + prise.demi_h + JEU])


def prendre(case, prise, vue=False, objet=None, apres_reset=None, pos=None):
    """Saisit l'objet de la case. `objet` est optionnel et sert uniquement a la
    mesure de banc, levee et inclinaison ; sans lui le verdict est le contact.
    `apres_reset` est un crochet de banc pour decaler l'objet, voir campagne.py."""
    # pos fourni = point de prise mesure par la vision, voir vision.py.
    # Absent, on le reconstruit depuis le compartiment comme avant.
    pos = pose_case(case, prise) if pos is None else np.asarray(pos, float)
    if pos is None:
        return dict(etat="case_inconnue", case=case)
    pl = T.plan_prise(pos, asdict(prise), case=case)
    pl["case"] = case        # pour que executer joue l'approche
    base = dict(case=case, objet=objet, side=pl["side"])
    if not pl["ok"]:
        return dict(base, etat="hors_plage_main", detail=pl["etat"])
    base.update(err_mm=pl["err"] * 1000.0,
                ori_deg=float(np.degrees(pl["erro"])))
    if pl["err"] > SEUIL_IK:
        return dict(base, etat="ik_inatteignable")
    r = T.executer(pl, vue=vue, objet=objet, apres_reset=apres_reset)
    base.update(contact=r["contact"], pts=r["pts"], touche=r["touche"])
    for k in ("pts_tendu", "incl_tendu", "err_tendu", "pen_tendu"):
        if k in r:
            base[k] = r[k]
    if not r["contact"]:
        return dict(base, etat="pas_de_contact")
    if objet is not None:
        if "levee" not in r:
            # executer ne mesure la levee que si le corps existe. Pas de corps
            # de ce nom dans la scene : config.CASES et la scene generee se
            # contredisent, ce n'est pas un echec de prise.
            return dict(base, etat="objet_absent")
        base.update(levee_mm=r["levee"] * 1000.0, incl=r["incl"])
        if r["pts"] == 0 or r["levee"] < SEUIL_LEVEE or r["incl"] > SEUIL_INCL:
            return dict(base, etat="objet_perdu")
    return dict(base, etat="ok")


if __name__ == "__main__":
    vue = "--vue" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(args) == 2:
        essais = [(int(args[0]), args[1])]
    else:
        essais = [(k, C.CASES[k]["nom"]) for k in sorted(C.CASES)]
    print(f"{'case':6}{'objet':11}{'bras':7}{'ecart_nominal_mm':>18}{'err_mm':>8}"
          f"{'ori_deg':>9}{'levee_mm':>10}{'incl':>7}{'pts':>5}  etat")
    for case, nom in essais:
        pr = PRISES[nom]
        pn = pose_case(case, pr)
        mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
        mujoco.mj_forward(T.M, T.D)
        pv = T.D.xpos[T.bid(nom)].copy()
        ecart = float(np.linalg.norm(pn - pv)) * 1000.0 if pn is not None else float("nan")
        r = prendre(case, pr, vue=vue, objet=nom)
        g = lambda k, d="-": (f"{r[k]:.1f}" if k in r else d)
        print(f"{case:<6}{nom:11}{r.get('side','-'):7}{ecart:18.3f}"
              f"{g('err_mm'):>8}{g('ori_deg'):>9}{g('levee_mm'):>10}"
              f"{g('incl'):>7}{str(r.get('pts','-')):>5}  {r['etat']}")

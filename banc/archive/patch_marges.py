#!/usr/bin/env python3
"""Pre-ouverture calculee sur LA case visee, et verdict de marge par case.

    python3 patch_marges.py
    python3 marges.py                  la table des neuf cases

Jusqu'ici la pince descendait pre-ouverte a diametre + 12 mm, quelle que soit
la place disponible. Dans une case etroite elle touchait les parois : la
seringue, 22 mm, pre-ouverte a 34 mm, plus deux patins de 15.1 mm, faisait
64 mm dans une case de 58. Dans une case large elle restait inutilement
serree : les ciseaux, 12 mm, dans une case de 140 x 95, n'avaient que 6 mm
de jeu de chaque cote.

Desormais la pince s'ouvre autant que la case visee le permet, jusqu'a son
ouverture maximale, et marges.py MESURE pour chaque case, sur la geometrie
reelle, le jeu restant entre les mors et le plateau, et entre les mors et
l'objet. Mesure et non calcule : la largeur de prise ne dit rien des parties
plus larges de l'objet, les anneaux des ciseaux par exemple.

Le calcul est exact. L'empreinte des mors ouverts est un rectangle :
(ouverture + hors-tout des patins) selon la direction d'ouverture, sur
l'epaisseur des mors en travers. Il est centre sur le point de prise et tourne
de l'angle des mors. On cherche la plus grande ouverture pour laquelle ses
quatre coins restent dans la case, a GARDE_PAROI de chaque paroi. Ca couvre
les prises en biais, comme les ciseaux a 57.7 deg, et les points de prise
decales du centre, comme la seringue prise au milieu de son corps.

Seuils, sur le jeu entre CHAQUE mors et l'objet :
    confortable   5 mm et plus
    serre         2 a 5 mm
    au poil       0.5 a 2 mm, la precision de visee devient critique
    impossible    moins de 0.5 mm

GARDE_PAROI et CONFORT se reglent dans config.py s'ils y sont definis, sinon
les valeurs ci-dessus s'appliquent.

Sauvegarde dans prendre.py.avant_marges.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "prendre.py"

AVANT_PRISES = "def prises_du_banc():"
NOUVEAU = '''# Jeu laisse entre la face exterieure des mors et chaque paroi de la case.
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


def prises_du_banc():'''

VIEUX_FIN = '''                           ouv_pre=fi.get("ouv_pre") or 0.0)
    return p'''
NEUF_FIN = ''')
        # Pre-ouverture : la plus grande qui tienne dans LA case visee, autour
        # du vrai point de prise. Meme regle pour un objet modelise et pour un
        # cylindre de test.
        xy = np.array(fi["pos"][:2]) if fi is not None else centre_case(k)
        p[nom].ouv_pre, _LIMITE[nom] = ouverture_dispo(k, xy, p[nom].angle)
    return p'''

MARGES = '''#!/usr/bin/env python3
"""Marge de prise par case, MESUREE sur la geometrie reelle.

    python3 marges.py
    SCENE=scene_medicale.xml python3 marges.py

Pour chaque case : taille de la case, ouverture de la pince pendant la
descente et ce qui la limite, puis deux distances minimales mesurees sur toute
la descente, de la pre-descente a la prise :

    patin/plateau   les mors ne doivent jamais toucher le fond ni une paroi
    patin/objet     le jeu reel entre chaque mors et l'objet

Le jeu est mesure et non calcule : la largeur de prise d'une fiche ne dit rien
des anneaux et des lames des ciseaux, plus larges que les 12 mm du point de
prise. Annonces 18.6 mm par le calcul, il en restait reellement 6.4.

Verdict sur le jeu reel, seuils dans prendre.CONFORT : confortable, serre,
au poil, impossible. Ne modifie rien. Une a deux secondes par case, chaque
trajectoire est planifiee.
"""
from dataclasses import asdict

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

m = T.M
d = mujoco.MjData(m)
ft = np.zeros(6)
nb = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
PLATEAU = [g for g in range(m.ngeom)
           if nb(m.geom_bodyid[g]) == "plateau" and m.geom_contype[g]]


def mesure(k):
    nom = C.CASES[k]["nom"]
    pr = P.PRISES[nom]
    pl = T.plan_prise(P.pose_case(k, pr), asdict(pr), case=k)
    if not pl["ok"]:
        return None, pl["etat"]
    side = pl["side"]
    h = T.MAINS[side]
    x = h.serrer_a(min(0.094, pl["ouv_pre"]))[0]
    q = h.q_de(0.0 if x is None else x)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nom)
    obj = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
    ip = 2 + int(pl["ns"])
    dp = do = 1.0
    for dg in pl["diag"][1:ip + 1]:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for a, j in enumerate(T.BRAS[side]):
            d.qpos[m.jnt_qposadr[j]] = dg["q"][a]
        for ja in h.qadr:
            d.qpos[ja] = q
        mujoco.mj_forward(m, d)
        for gp in h.bouts:
            for g in PLATEAU:
                dp = min(dp, mujoco.mj_geomDistance(m, d, gp, g, 0.2, ft))
            for g in obj:
                do = min(do, mujoco.mj_geomDistance(m, d, gp, g, 0.2, ft))
    return (dp, do), None


def verdict(j):
    K = P.CONFORT
    return ("confortable" if j >= K["confortable"] else
            "serre" if j >= K["serre"] else
            "au poil" if j >= K["au_poil"] else
            "TOUCHE L OBJET" if j < 0 else "impossible")


print(f"  {'case':<5}{'objet':<22}{'type':<9}{'case mm':>11}{'ouv':>7}"
      f"{'limite':>9}{'patin/plateau':>15}{'patin/objet':>13}  verdict")
for k in sorted(C.CASES):
    r = P.marges(k)
    u, v = r["taille"]
    tete = (f"  {k:<5}{r['nom']:<22}{'modele' if r['modele'] else 'cylindre':<9}"
            f"{u*1000:5.0f}x{v*1000:<5.0f}{r['ouv']*1000:7.1f}{r['limite']:>9}")
    res, err = mesure(k)
    if res is None:
        print(tete + f"   plan impossible : {err}")
        continue
    dp, do = res
    alerte = "   PAROI TOUCHEE" if dp < 0 else ""
    print(tete + f"{dp*1000:13.1f}mm{do*1000:11.1f}mm  {verdict(do)}{alerte}")
print("\\n  distances minimales sur la descente, de la pre-descente a la prise")
print("  limite = case : la pince s'ouvre jusqu'a GARDE_PAROI des parois ;")
print("           pince : elle est a son ouverture maximale.")
'''


def main():
    if not F.exists():
        sys.exit("prendre.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "def ouverture_dispo" in s:
        sys.exit("deja greffe, rien a faire")
    for v in (AVANT_PRISES, VIEUX_FIN):
        if s.count(v) != 1:
            sys.exit(f"ancrage trouve {s.count(v)} fois au lieu d'une :\\n{v[:60]}\\n"
                     "patch_preouverture.py a-t-il ete passe ?")
    s = s.replace(AVANT_PRISES, NOUVEAU, 1).replace(VIEUX_FIN, NEUF_FIN, 1)
    (ICI / "prendre.py.avant_marges").write_text(F.read_text())
    F.write_text(s)
    (ICI / "marges.py").write_text(MARGES)
    print("prendre.py greffe, marges.py ecrit.")
    print("essayer :  python3 marges.py")


if __name__ == "__main__":
    main()

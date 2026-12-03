"""Campagne d'essais : taux de reussite, et tolerance au mauvais placement.

    python3 campagne.py                       10 essais, flacon, decalage 5 mm
    python3 campagne.py flacon -n 10 --mm 5
    python3 campagne.py flacon --balayage      cherche la limite de tolerance

Deux questions, deux usages.

Le taux de reussite repond au critere de sortie de la feuille de route : le bras
tient dix executions d'affilee. Chaque essai repart de la keyframe, donc les
essais sont independants et non un enchainement qui se degrade.

La tolerance repond a une question de fabrication : avec quelle precision le
compartiment doit-il tenir l'objet. L'objet est decale d'un tirage aleatoire
dans sa case, en x, en y et en rotation autour de la verticale, APRES la
planification. Le planificateur ne le sait donc pas, exactement comme mercredi
ou il ne connaitra que la pose nominale du compartiment.

Le tirage est deterministe, graine fixe : la meme campagne rejouee donne les
memes essais, sinon on ne peut rien comparer.

Lecture du balayage : la tolerance utile est le plus grand decalage pour lequel
tous les essais passent. C'est ce chiffre qui part au binome qui fabrique le
plateau, pas une moyenne.
"""
import sys

import numpy as np
import mujoco

import prendre as P
import tars as T


def arg(nom, defaut, conv=float):
    return conv(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


def decalage(nom, dx, dy, dtheta):
    """Crochet qui decale l'objet dans sa case juste avant l'execution."""
    j = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_JOINT, f"{nom}_free")
    assert j >= 0, f"{nom}_free introuvable"
    qa = T.M.jnt_qposadr[j]

    def f(m, d):
        d.qpos[qa] += dx
        d.qpos[qa + 1] += dy
        c, s = np.cos(dtheta / 2.0), np.sin(dtheta / 2.0)
        d.qpos[qa + 3:qa + 7] = [c, 0.0, 0.0, s]
    return f


def un_essai(nom, case, pr, dx, dy, dth):
    r = P.prendre(case, pr, objet=nom, apres_reset=decalage(nom, dx, dy, dth))
    return r


def campagne(nom, n, mm, graine=20261202, verbeux=True):
    """n essais avec un decalage tire dans un disque de rayon mm millimetres."""
    case, pr = P.CASE_DE[nom], P.PRISES[nom]
    rng = np.random.default_rng(graine)
    res = []
    if verbeux:
        print(f"{'essai':6}{'dx_mm':>7}{'dy_mm':>7}{'rot_deg':>9}"
              f"{'levee_mm':>10}{'incl':>7}{'pts':>5}  etat")
    for k in range(n):
        a = rng.uniform(0.0, 2.0 * np.pi)
        r = rng.uniform(0.0, mm / 1000.0)
        dx, dy = r * np.cos(a), r * np.sin(a)
        dth = rng.uniform(-np.pi / 12.0, np.pi / 12.0)   # 15 degres
        e = un_essai(nom, case, pr, dx, dy, dth)
        res.append((dx, dy, dth, e))
        if verbeux:
            g = lambda c, d="-": (f"{e[c]:.1f}" if c in e else d)
            print(f"{k+1:<6}{dx*1000:7.1f}{dy*1000:7.1f}{np.degrees(dth):9.1f}"
                  f"{g('levee_mm'):>10}{g('incl'):>7}"
                  f"{str(e.get('pts','-')):>5}  {e['etat']}")
    ok = sum(1 for *_, e in res if e["etat"] == "ok")
    if verbeux:
        print(f"\n{ok}/{n} reussites a {mm:.0f} mm de decalage maxi")
        if ok < n:
            causes = {}
            for *_, e in res:
                if e["etat"] != "ok":
                    causes[e["etat"]] = causes.get(e["etat"], 0) + 1
            print("echecs :", ", ".join(f"{v} x {k}" for k, v in causes.items()))
            pires = sorted((e.get("incl", 0.0) for *_, e in res), reverse=True)[:3]
            print("inclinaisons les plus fortes :",
                  ", ".join(f"{v:.1f}" for v in pires), "degres")
    return ok, n, res


if __name__ == "__main__":
    nom = next((a for a in sys.argv[1:] if not a.startswith("-")), "flacon")
    if "--balayage" in sys.argv:
        n = int(arg("-n", 5))
        print(f"balayage de tolerance sur {nom}, {n} essais par palier\n")
        print(f"{'decalage_mm':>12}{'reussites':>11}")
        limite = None
        for mm in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0):
            ok, tot, _ = campagne(nom, n, mm, verbeux=False)
            print(f"{mm:12.0f}{ok:>7}/{tot}")
            if ok == tot:
                limite = mm
            else:
                break
        print()
        if limite is None:
            print("Meme sans decalage la prise ne passe pas tous les essais : "
                  "ce n'est pas un probleme de tolerance, c'est la prise.")
        else:
            print(f"Tolerance utile : {limite:.0f} mm. Le compartiment doit tenir "
                  f"l'objet a mieux que ca, rotation de 15 degres comprise.")
    else:
        campagne(nom, int(arg("-n", 10)), arg("--mm", 5.0))

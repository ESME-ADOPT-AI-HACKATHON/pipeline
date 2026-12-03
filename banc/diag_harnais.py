#!/usr/bin/env python3
"""Les bras passent-ils sous les sangles du harnais ?

    python3 make_harnais.py
    HARNAIS=1 SCENE=scene_medicale.xml python3 diag_harnais.py
    HARNAIS=1 SCENE=scene_medicale.xml python3 diag_harnais.py 8 --detail

Mesure sur la SEQUENCE COMPLETE reellement jouee par tars.executer : approche
(T-pose, ciel, au-dessus de la case, depart) puis le plan (transit,
pre-descente, descente, prise, levee). La note de la nuit du 3 ne mesurait que
les 27 points du plan, et la vrille s'etait justement cachee dans l'approche.

Par pose commandee, distance mini entre chaque geom de bras et chaque plaque de
sangle, par mj_geomDistance sur la geometrie reelle. Sortie :

    jeu          la plus petite distance de toute la sequence, negative = traverse
    phase        ou elle se produit, approche ou plan
    corps        quel segment de bras touche
    t, depuis A  ou le long de la sangle, t = 0 a l'epaule, t = 1 a l'accroche

La position le long de la sangle est ce qui separe les deux cas : pres de
l'epaule, la sangle repose dessus par construction et une vraie sangle
s'accommoderait ; a mi-portee, le bras passe reellement DESSOUS, entre la
sangle et le corps, et c'est redhibitoire.

shoulder_pitch et shoulder_roll sont exclus, comme dans le modele ecrit par
scene/sangles.py. Cinematique pure, aucune physique.
"""
import dataclasses
import importlib.util
import os
import pathlib
import sys

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

m = T.M
d = mujoco.MjData(m)
ft = np.zeros(6)
gnm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
SAN = {gnm(g): g for g in range(m.ngeom) if gnm(g).startswith("sangle")}
if not SAN:
    sys.exit("aucune plaque de sangle dans cette scene.\n"
             "  python3 make_harnais.py\n"
             "  HARNAIS=1 SCENE=%s python3 diag_harnais.py" % T.SCENE)

SUFF = ("shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link",
        "wrist_yaw_link", "dex1_base_link", "dex1_finger_link_1",
        "dex1_finger_link_2", "dex1_camera_link")
TORSE = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")


def sommets_sangle():
    t = pathlib.Path(os.environ.get(
        "THOMAS", os.path.expanduser("~/thomas_src/thomas-main")))
    f = t / "scene" / "sangles.py"
    if not f.exists():
        return None
    sp = importlib.util.spec_from_file_location("sangles_thomas", f)
    mo = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mo)
    return {c: mo.sommets(c) for c in ("gauche", "droite")}


SOM = sommets_sangle()


def geoms_bras(side):
    out = []
    for u in SUFF:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{u}")
        if b < 0:
            continue
        out += [(u, g) for g in range(m.ngeom)
                if m.geom_bodyid[g] == b and m.geom_contype[g]]
    return out


def une_case(k, detail=False):
    nom = C.CASES[k]["nom"]
    pr = P.PRISES[nom]
    pl = T.plan_prise(P.pose_case(k, pr), dataclasses.asdict(pr), case=k)
    if not pl["ok"]:
        print(f"  {k:<5}{nom:<22} plan impossible, {pl['etat']}")
        return None
    side = pl["side"]
    gb = geoms_bras(side)
    app = T.approche(side, k, pl["poses"][0])[0]
    seq = [("approche", i, q) for i, q in enumerate(app)] + \
          [("plan", i, q) for i, q in enumerate(pl["poses"])]
    bc = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_elbow_link")
    pire = (9.9, "", "", "", None)
    ymax = 0.0
    lignes = []
    for ph, i, q in seq:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for a, x in q.items():
            d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = x
        mujoco.mj_forward(m, d)
        Rt, pt = d.xmat[TORSE].reshape(3, 3), d.xpos[TORSE]
        coude = Rt.T @ (d.xpos[bc] - pt)
        ymax = max(ymax, abs(coude[1]))
        j, qui, oucn = 9.9, "", ""
        for u, g in gb:
            for cn, sg in SAN.items():
                x = mujoco.mj_geomDistance(m, d, g, sg, 0.35, ft)
                if x < j:
                    j, qui, oucn = x, u, cn
                    pw = Rt.T @ (ft[3:6] - pt)
        if j < pire[0]:
            pire = (j, f"{ph} {i}", qui, oucn, pw.copy())
        lignes.append((ph, i, coude, j, qui))
    if detail:
        print(f"\n  {'phase':10}{'i':>4}{'coude_y':>9}{'coude_z':>9}{'sangle':>10}  corps")
        for ph, i, c, j, qui in lignes:
            print(f"  {ph:10}{i:4d}{c[1]*1000:9.1f}{c[2]*1000:9.1f}"
                  f"{j*1000:10.1f}  {qui}")
    j, ou, qui, cn, pw = pire
    t, dA = float("nan"), float("nan")
    if SOM is not None and pw is not None:
        A, B, _ = SOM["gauche" if cn.endswith("gauche") else "droite"]
        ab = B - A
        t = float(np.clip(np.dot(pw - A, ab) / np.dot(ab, ab), 0.0, 1.0))
        dA = t * float(np.linalg.norm(ab))
    return dict(case=k, nom=nom, side=side, jeu=j, ou=ou, corps=qui,
                t=t, dA=dA, ymax=ymax)


if __name__ == "__main__":
    detail = "--detail" in sys.argv
    cases = [int(a) for a in sys.argv[1:] if not a.startswith("-")] or sorted(C.CASES)
    print(f"scene {T.SCENE}, {len(SAN)} plaques")
    if SOM is None:
        print("  depot thomas introuvable : position le long de la sangle non calculee")
    print(f"  {'case':<5}{'objet':<22}{'bras':<6}{'jeu':>9}{'coude |y|':>11}"
          f"{'phase':>13}{'corps':>20}{'t':>6}{'depuis A':>10}")
    res = []
    for k in cases:
        r = une_case(k, detail)
        if r is None:
            continue
        res.append(r)
        print(f"  {r['case']:<5}{r['nom']:<22}{r['side']:<6}{r['jeu']*1000:7.1f}mm"
              f"{r['ymax']*1000:9.0f}mm{r['ou']:>13}{r['corps']:>20}"
              f"{r['t']:6.2f}{r['dA']*1000:8.0f}mm"
              + ("  TRAVERSE" if r["jeu"] < 0 else ""))
    if res:
        p = min(res, key=lambda r: r["jeu"])
        print(f"\n  pire jeu {p['jeu']*1000:.1f} mm, case {p['case']} {p['nom']}, "
              f"{p['corps']}, a {p['dA']*1000:.0f} mm de l'epaule")

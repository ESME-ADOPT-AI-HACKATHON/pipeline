"""Jumeau numerique : l'objet de la scene va la ou la camera voit le vrai.

Viser la pose reelle d'un objet n'a de sens en simulation que si l'objet
simule y est aussi. Sinon la pince se referme sur le vide, a l'endroit ou
est l'objet reel, pendant que l'objet de la scene attend au centre de sa
case. Ce module fait donc deux choses dans l'ordre :

  1. il pose l'objet de la scene a la position et a l'orientation vues,
     en modifiant la keyframe d'ou chaque geste repart ;
  2. il saisit l'objet a cette pose : point de prise transporte avec
     l'objet, mors orientes perpendiculairement a son axe long.

La keyframe est restauree apres chaque geste, quoi qu'il arrive : le geste
suivant, ou un appel a api.saisir_case, repart de la scene nominale.

Ce que la vision donne et ce qu'on en fait. Son angle est l'axe long de
l'objet vu de dessus, sans sens, plie dans [-90, 90). On le compare a
l'axe long de l'objet simule, mesure une fois sur sa geometrie par une
analyse en composantes principales, ce qui est la meme grandeur. L'ecart
est ramene dans [-90, 90) : on suppose l'objet reel a moins d'un quart de
tour de sa pose nominale, ce qui leve l'ambiguite du demi-tour.

Les objets isotropes vus de dessus (rapport largeur/longueur au-dela de
SEUIL_ISOTROPE) ne sont pas tournes : leur orientation ne change rien a la
prise. Dans la scene actuelle c'est le cas du doliprane, du serum, du
rouleau, des gants et de libre_2, que le pole modelisation a simplifies en
carres ou en disques. L'angle vu pour eux n'a pas d'objet en simulation.
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any

import mujoco
import numpy as np

import config as C
import prendre as P
import tars as T

SEUIL_ISOTROPE: float = 0.80   # largeur / longueur au-dela : pas d'axe utile
PEN_MAX: float = 0.002         # m, penetration tolerable apres placement
ICI: pathlib.Path = pathlib.Path(__file__).resolve().parent


# ---- geometrie de chaque objet, mesuree une fois --------------------------

def _descendants(b: int) -> set[int]:
    out: set[int] = set()
    for i in range(T.M.nbody):
        j = i
        while j > 0:
            if j == b:
                out.add(i)
                break
            j = int(T.M.body_parentid[j])
    return out


def _points_xy(d: mujoco.MjData, corps: set[int]) -> np.ndarray:
    """Points du contour vu de dessus, toutes geoms du corps comprises."""
    M = T.M
    pts: list[np.ndarray] = []
    for g in range(M.ngeom):
        if int(M.geom_bodyid[g]) not in corps:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        p = d.geom_xpos[g]
        s = M.geom_size[g]
        t = int(M.geom_type[g])
        if t == int(mujoco.mjtGeom.mjGEOM_MESH):
            m = int(M.geom_dataid[g])
            a, n = int(M.mesh_vertadr[m]), int(M.mesh_vertnum[m])
            pts.extend(p + M.mesh_vert[a:a + n] @ R.T)
        elif t == int(mujoco.mjtGeom.mjGEOM_BOX):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        pts.append(p + R @ (s * np.array([sx, sy, sz])))
        elif t in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            for th in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False):
                for sz in (-1, 1):
                    pts.append(p + R @ np.array([s[0] * np.cos(th), s[0] * np.sin(th), sz * s[1]]))
        elif t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            for th in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False):
                pts.append(p + np.array([s[0] * np.cos(th), s[0] * np.sin(th), 0.0]))
    return np.array(pts, dtype=float)[:, :2] if pts else np.zeros((0, 2))


def _pliage(a: float, demi: float = 90.0) -> float:
    """Angle ramene dans [-demi, demi)."""
    return (a + demi) % (2.0 * demi) - demi


_GEO: dict[str, dict[str, Any]] = {}


def geometrie(nom: str) -> dict[str, Any]:
    """Centre, axe long, etendue et joint libre de l'objet, a sa pose nominale."""
    if nom in _GEO:
        return _GEO[nom]
    M = T.M
    b = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, nom)
    if b < 0:
        raise KeyError(f"pas de corps {nom} dans la scene")
    j = int(M.body_jntadr[b])
    if j < 0 or int(M.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise KeyError(f"{nom} n'a pas de joint libre : impossible de le deplacer")
    d = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, d, 0)
    mujoco.mj_forward(M, d)
    corps = _descendants(b)
    xy = _points_xy(d, corps)
    c = xy.mean(0)
    X = xy - c
    _w, V = np.linalg.eigh(X.T @ X)
    long_, court = V[:, 1], V[:, 0]
    ul, uc = X @ long_, X @ court
    centre = c + long_ * (ul.max() + ul.min()) / 2.0 + court * (uc.max() + uc.min()) / 2.0
    L, l = float(ul.max() - ul.min()), float(uc.max() - uc.min())
    case = next(k for k in C.CASES if C.CASES[k]["nom"] == nom)
    geo = dict(
        corps=b, geoms=frozenset(g for g in range(M.ngeom) if int(M.geom_bodyid[g]) in corps),
        qa=int(M.jnt_qposadr[j]), case=int(case), centre=centre,
        psi=_pliage(math.degrees(math.atan2(long_[1], long_[0]))),
        L=L, l=l, isotrope=(l / L) > SEUIL_ISOTROPE,
        pen_nominale=_penetration(d, frozenset(
            g for g in range(M.ngeom) if int(M.geom_bodyid[g]) in corps)),
        prise_nominale=np.array(P.pose_case(case, P.PRISES[nom]), dtype=float),
        mors_nominal=float(P.PRISES[nom].angle),
    )
    _GEO[nom] = geo
    return geo


# ---- placer l'objet --------------------------------------------------------

def _penetration(d: mujoco.MjData, geoms: frozenset[int]) -> float:
    """Plus forte interpenetration entre l'objet et le reste de la scene, m."""
    pire = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (int(c.geom1) in geoms) != (int(c.geom2) in geoms):
            pire = max(pire, -float(c.dist))
    return pire


def _quat_z(a: float) -> np.ndarray:
    return np.array([math.cos(a / 2.0), 0.0, 0.0, math.sin(a / 2.0)])


def _pose_qpos(geo: dict[str, Any], q0: np.ndarray, centre: np.ndarray,
               dpsi_deg: float) -> np.ndarray:
    """qpos du joint libre qui met le centre de l'objet en `centre` et le tourne
    de dpsi autour de la verticale passant par son centre."""
    a = math.radians(dpsi_deg)
    Rz = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q = q0.copy()
    q[0:2] = centre + Rz @ (q0[0:2] - geo["centre"])
    nq = np.zeros(4)
    mujoco.mju_mulQuat(nq, _quat_z(a), q0[3:7])
    q[3:7] = nq / np.linalg.norm(nq)
    return q


def _essai(geo: dict[str, Any], q0: np.ndarray, centre: np.ndarray,
           dpsi: float) -> tuple[np.ndarray, float]:
    """Pose candidate et penetration qu'elle provoque."""
    q = _pose_qpos(geo, q0, centre, dpsi)
    key = T.M.key_qpos[0].copy()
    key[geo["qa"]:geo["qa"] + 7] = q
    d = mujoco.MjData(T.M)
    d.qpos[:] = key
    mujoco.mj_forward(T.M, d)
    return q, _penetration(d, geo["geoms"])


def _centre_de_case(case: int) -> np.ndarray:
    d = json.loads((ICI / "cases.json").read_text(encoding="utf-8"))["cases"]
    cx, cy = (float(v) for v in d[str(case)]["centre_plateau"])
    dx, dy = decalage_plateau()
    return np.array([cx + dx, cy + dy])


_DEC: list[tuple[float, float] | None] = [None]


def decalage_plateau() -> tuple[float, float]:
    """Translation plateau -> monde, lue sur les sites des compartiments."""
    if _DEC[0] is not None:
        return _DEC[0]
    d = json.loads((ICI / "cases.json").read_text(encoding="utf-8"))["cases"]
    dm = mujoco.MjData(T.M)
    mujoco.mj_resetDataKeyframe(T.M, dm, 0)
    mujoco.mj_forward(T.M, dm)
    ex, ey = [], []
    for e in d.values():
        s = mujoco.mj_name2id(T.M, mujoco.mjtObj.mjOBJ_SITE, str(e["site"]))
        if s >= 0:
            ex.append(float(dm.site_xpos[s][0]) - float(e["centre_plateau"][0]))
            ey.append(float(dm.site_xpos[s][1]) - float(e["centre_plateau"][1]))
    _DEC[0] = (sum(ex) / len(ex), sum(ey) / len(ey))
    return _DEC[0]


def placer(nom: str, centre: np.ndarray, psi_vu: float | None) -> dict[str, Any]:
    """Pose l'objet de la scene au centre vu, tourne selon l'axe vu.

    Si la pose demandee fait traverser une paroi, l'objet est ramene vers le
    centre de sa case, puis sa rotation reduite, jusqu'a ce qu'il tienne. Le
    compte rendu dit ce qui a ete demande et ce qui a ete applique : un
    ecart signale une calibration ou une disposition a revoir.
    """
    geo = geometrie(nom)
    q0 = T.M.key_qpos[0, geo["qa"]:geo["qa"] + 7].copy()
    dpsi = 0.0
    if psi_vu is not None and not geo["isotrope"]:
        dpsi = _pliage(float(psi_vu) - geo["psi"])
    voulu = np.asarray(centre, dtype=float)
    seuil = max(PEN_MAX, geo["pen_nominale"] + 0.001)
    vers = _centre_de_case(geo["case"])
    choix = None
    for f_rot in (1.0, 0.5, 0.0):
        for f_tr in (0.0, 0.25, 0.5, 0.75, 1.0):
            c = voulu + f_tr * (vers - voulu)
            q, pen = _essai(geo, q0, c, dpsi * f_rot)
            if pen <= seuil:
                choix = (q, c, dpsi * f_rot, pen, f_tr, f_rot)
                break
        if choix is not None:
            break
    if choix is None:
        q, pen = _essai(geo, q0, vers, 0.0)
        choix = (q, vers, 0.0, pen, 1.0, 0.0)
    q, c, dp, pen, f_tr, f_rot = choix
    T.M.key_qpos[0, geo["qa"]:geo["qa"] + 7] = q
    return dict(q0=q0, centre=c, dpsi=dp, dpsi_voulu=dpsi, pen=pen,
                recale_mm=1000.0 * float(np.linalg.norm(c - voulu)),
                rotation_reduite=f_rot < 1.0 and abs(dpsi) > 0.5)


def restaurer(nom: str, q0: np.ndarray) -> None:
    geo = geometrie(nom)
    T.M.key_qpos[0, geo["qa"]:geo["qa"] + 7] = q0


# ---- ce que la case laisse passer : voir mors.py ---------------------------

import mors as _mors

fenetre = _mors.fenetre
borner = _mors.borner


def exporter_geometries() -> dict[str, Any]:
    """Ecrit geometries.json : ce que la fenetre de controle doit savoir de
    chaque objet pour dessiner la pince, sans charger MuJoCo."""
    out: dict[str, Any] = {}
    for k in sorted(C.CASES):
        nom = C.CASES[k]["nom"]
        try:
            g = geometrie(nom)
        except KeyError:
            continue
        out[nom] = dict(case=g["case"], psi=g["psi"], isotrope=bool(g["isotrope"]),
                        mors_nominal=g["mors_nominal"], L_mm=1000.0 * g["L"],
                        l_mm=1000.0 * g["l"])
    (ICI / "geometries.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ---- saisir a la pose vue --------------------------------------------------

def case_la_plus_proche(xy: np.ndarray) -> int:
    d = json.loads((ICI / "cases.json").read_text(encoding="utf-8"))["cases"]
    dx, dy = decalage_plateau()
    return int(min(d, key=lambda k: (float(d[k]["centre_plateau"][0]) + dx - xy[0]) ** 2
                   + (float(d[k]["centre_plateau"][1]) + dy - xy[1]) ** 2))


def saisir_pose(nom: str, centre_monde: Any, psi_vu: float | None, vue: bool = False,
                regle: str = "perpendiculaire", visee: str = "zone") -> dict[str, Any]:
    """Pose l'objet a la pose vue, le saisit, le tend, restaure la scene.

    `centre_monde` : centre de l'objet vu, (x, y) en metres, repere monde.
    `psi_vu` : axe long vu, degres, repere plateau (= monde, translation seule).
    `regle` : "perpendiculaire" oriente l'ouverture des mors a 90 degres de
    l'axe long, ce que demande la mission ; "rigide" fait tourner l'angle
    nominal avec l'objet, ce qui garde la relation validee sur le banc. Les
    deux coincident pour la seringue, la compresse et le pansement, dont
    l'angle nominal est deja perpendiculaire ; elles different de 12 degres
    pour les ciseaux, dont l'angle nominal est impose par la case. "case"
    garde l'angle nominal.

    `visee` : "zone" vise le point de prise transporte avec l'objet, ramene
    dans la zone que la case laisse a la pince (mors.borner_visee) ; "objet"
    vise ce point sans borne. Mesure du 3 decembre : viser l'objet sans
    borne fait rater la seringue des 2 mm de decalage en travers.
    """
    geo = geometrie(nom)
    pl = placer(nom, np.asarray(centre_monde, float)[:2], psi_vu)
    try:
        a = math.radians(pl["dpsi"])
        Rz = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        p0 = geo["prise_nominale"]
        pos = p0.copy()
        pos[0:2] = pl["centre"] + Rz @ (p0[0:2] - geo["centre"])
        vise_objet = pos.copy()
        visee_bornee, du, dv = False, 0.0, 0.0
        if visee == "zone":
            xy, visee_bornee, du, dv = _mors.borner_visee(nom, p0[0:2], pos[0:2])
            pos[0:2] = xy
        if geo["isotrope"] or regle == "case":
            voulu = geo["mors_nominal"]
        elif regle == "rigide":
            voulu = _pliage(geo["mors_nominal"] - pl["dpsi"])
        else:
            voulu = _mors.perpendiculaire(geo["psi"] + pl["dpsi"])
        # La case a le dernier mot : une pince tournee au-dela de ce qu'elle
        # laisse passer accroche les rebords et se ferme dans le vide.
        mors, borne = (voulu, False) if geo["isotrope"] else borner(nom, voulu)
        case = case_la_plus_proche(pl["centre"])
        prise = dataclasses.replace(P.PRISES[nom], angle=float(mors))
        import api as _api
        brut = P.prendre(case, prise, vue=vue, objet=nom, pos=pos)
        r = dict(_api._normalise(brut, nom, case))
        r.update(visee_bornee=bool(visee_bornee),
                 visee_ecart_mm=1000.0 * float(np.linalg.norm(pos[0:2] - vise_objet[0:2])),
                 case=case, mors=float(mors), mors_voulu=float(voulu), mors_borne=bool(borne),
                 dpsi=float(pl["dpsi"]),
                 dpsi_voulu=float(pl["dpsi_voulu"]), recale_mm=pl["recale_mm"],
                 rotation_reduite=pl["rotation_reduite"], pen_mm=1000.0 * pl["pen"],
                 centre=[float(v) for v in pl["centre"]], isotrope=geo["isotrope"])
        return r
    finally:
        restaurer(nom, pl["q0"])

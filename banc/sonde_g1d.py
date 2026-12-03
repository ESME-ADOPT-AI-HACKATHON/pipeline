#!/usr/bin/env python3
"""Sonde un MJCF de G1-D : tout ce que le banc T.A.R.S.-Med doit savoir pour
y basculer. Ne modifie rien, imprime un rapport.

    python3 sonde_g1d.py models/g1_dex1.xml

Le banc depend de noms exacts et de quatre constantes mesurees. Cette sonde
verifie les premiers et remesure les secondes sur le modele fourni :

    ik.arm_joints()   remonte de {cote}_wrist_yaw_link jusqu'a torso_link
    mains.Dex1Mujoco  exige les joints {cote}_dex1_finger_joint_1 et _2
    tars.SITE         lit le site {cote}_tcp en site_pos, donc relatif a son
                      corps parent, qui doit etre wrist_yaw_link
    ik.AX_DOIGTS      suppose x du site vers les bouts de mors, y selon l'axe
                      d'ouverture

Les constantes remesurees sont OUV_0, OUV_MAX, les butees de course, et la
position du vrai centre de serrage dans le repere du poignet, qui est le `pos`
a ecrire dans le site tcp.
"""
import sys

import mujoco
import numpy as np

COTES = ("left", "right")
CHEMIN = sys.argv[1] if len(sys.argv) > 1 else "models/g1_dex1.xml"

m = mujoco.MjModel.from_xml_path(CHEMIN)
d = mujoco.MjData(m)

NJ = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
NB = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
NG = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
NS = lambda s: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) or ""
NA = lambda a: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
IDB = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
IDS = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
IDJ = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
# clefs entieres : les enums pybind11 ne se hachent pas comme des int
TYPJ = {int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge"}


def repos():
    """Etat de reference : keyframe 0 si elle existe, sinon qpos0."""
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    else:
        mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)


def act_de_joint(j):
    for a in range(m.nu):
        if m.actuator_trnid[a, 0] == j:
            return a
    return -1


def est_position(a):
    """Un actionneur en position a un gain fixe et un biais affine en -kp,-kv."""
    try:
        g = int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
        b = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
    except Exception:
        return None, None, None
    kp = float(m.actuator_gainprm[a, 0])
    kv = -float(m.actuator_biasprm[a, 2])
    return (g and b), kp, kv


def geoms_de(corps, collision=True):
    b = IDB(corps)
    if b < 0:
        return []
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b
            and (m.geom_contype[g] != 0 or not collision)]


def candidats(motif):
    return [NB(b) for b in range(m.nbody) if motif in NB(b).lower()]


def titre(t):
    print(f"\n--- {t}")


# ---------------------------------------------------------------- entete ----
print(f"=== {CHEMIN}")
print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} njnt={m.njnt} "
      f"ngeom={m.ngeom} nsite={m.nsite} nkey={m.nkey} neq={m.neq}")
print(f"timestep={m.opt.timestep} gravite={np.round(m.opt.gravity, 3)} "
      f"mujoco={mujoco.__version__}")
libres = [NJ(j) for j in range(m.njnt)
          if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
print(f"articulations libres : {libres or 'aucune, torse fixe'}")

# ------------------------------------------------------- corps attendus ----
titre("corps attendus par le banc")
ATTENDUS = [("torso_link", "torso"), ("pelvis", "pelvis")] + [
    (f"{c}_{x}", mot) for c in COTES
    for x, mot in (("wrist_yaw_link", "wrist_yaw"),
                   ("dex1_finger_link_1", "finger"),
                   ("dex1_finger_link_2", "finger"))]
for n, mot in ATTENDUS:
    b = IDB(n)
    print(f"  {'OK    ' if b >= 0 else 'ABSENT'} {n}"
          + ("" if b >= 0 else f"   corps contenant '{mot}' : {candidats(mot)[:6]}"))

# --------------------------------------------------------------- sites -----
titre(f"sites ({m.nsite})")
for s in range(m.nsite):
    print(f"  {NS(s):28} dans {NB(m.site_bodyid[s]):26} "
          f"pos={np.round(m.site_pos[s], 4)} quat={np.round(m.site_quat[s], 4)}")

# ------------------------------------------------------- chaine de bras ----
titre("chaine de bras vue par ik.arm_joints (torso_link -> wrist_yaw)")
for c in COTES:
    w = f"{c}_wrist_yaw_link"
    if IDB(w) < 0:
        print(f"  {c:6} {w} absent")
        continue
    sb, b, js = IDB("torso_link"), IDB(w), []
    while b > 0 and b != sb:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                js.append(j)
        b = m.body_parentid[b]
    etat = "OK" if len(js) == 7 else f"ATTENTION, {len(js)} au lieu de 7"
    print(f"  {c:6} {len(js)} rotoides  {etat}")
    for j in sorted(js):
        print(f"         {NJ(j):34} butees={np.round(m.jnt_range[j], 3)}")
    if b <= 0:
        print("         remontee arretee sans trouver torso_link")

# ----------------------------------------------------- joints de pince -----
titre("articulations de pince et leurs actionneurs")
fingers = {}
for c in COTES:
    for k in (1, 2):
        n = f"{c}_dex1_finger_joint_{k}"
        j = IDJ(n)
        if j < 0:
            autres = [NJ(x) for x in range(m.njnt) if "finger" in NJ(x).lower()
                      and c in NJ(x)]
            print(f"  ABSENT {n}   candidats : {autres[:4]}")
            continue
        fingers.setdefault(c, []).append(j)
        a = act_de_joint(j)
        pos, kp, kv = est_position(a) if a >= 0 else (None, 0, 0)
        print(f"  OK   {n:34} {TYPJ.get(int(m.jnt_type[j]), '?'):5} "
              f"axe={np.round(m.jnt_axis[j], 3)} butees={np.round(m.jnt_range[j], 4)}")
        if a < 0:
            print("         AUCUN ACTIONNEUR : executer ne pourra pas la piloter")
        else:
            print(f"         actionneur {NA(a):26} position={pos} kp={kp:.0f} "
                  f"kv={kv:.0f} ctrlrange={np.round(m.actuator_ctrlrange[a], 4)}")

# ------------------------------------------------------- actionneurs -------
titre(f"actionneurs ({m.nu})")
npos = sum(1 for a in range(m.nu) if est_position(a)[0])
print(f"  {npos}/{m.nu} en position. executer ecrit des consignes de position "
      "dans d.ctrl, donc les autres seraient mal pilotes.")
for a in range(m.nu):
    if not est_position(a)[0]:
        print(f"  PAS EN POSITION : {NA(a)}")

# -------------------------------------------- loi d'ouverture mesuree -----
titre("loi d'ouverture, mesuree sur les geoms de collision")
for c in COTES:
    js = sorted(fingers.get(c, []))
    g1 = geoms_de(f"{c}_dex1_finger_link_1")
    g2 = geoms_de(f"{c}_dex1_finger_link_2")
    if len(js) != 2 or not g1 or not g2:
        print(f"  {c:6} mesure impossible : {len(js)} joints, "
              f"{len(g1)} et {len(g2)} geoms de collision")
        continue
    g1, g2 = g1[0], g2[0]
    print(f"  {c:6} geoms {NG(g1)} / {NG(g2)}")
    ech, ft = [], np.zeros(6)
    for frac in np.linspace(0.0, 1.0, 11):
        repos()
        qs = []
        for j in js:
            lo, hi = m.jnt_range[j]
            q = lo + frac * (hi - lo)
            d.qpos[m.jnt_qposadr[j]] = q
            qs.append(q)
        mujoco.mj_forward(m, d)
        e = mujoco.mj_geomDistance(m, d, g1, g2, 0.5, ft)
        ech.append((frac, qs[0], qs[1], e))
    for frac, q1, q2, e in ech[:: (len(ech) - 1) // 2 or 1]:
        print(f"         frac={frac:.2f} q1={q1:+.4f} q2={q2:+.4f} "
              f"ouverture={e * 1000:7.2f} mm")
    qs0 = [m.jnt_range[j] for j in js]
    s2 = np.array([x[1] + x[2] for x in ech])
    ouv = np.array([x[3] for x in ech])
    A = np.vstack([s2, np.ones_like(s2)]).T
    (pente, cst), res, *_ = np.linalg.lstsq(A, ouv, rcond=None)
    ecart = float(np.max(np.abs(A @ [pente, cst] - ouv))) * 1000
    print(f"         ajustement ouverture = {pente:.4f}*(q1+q2) + "
          f"{cst * 1000:.2f} mm, ecart maxi {ecart:.3f} mm")
    repos()
    for j in js:
        d.qpos[m.jnt_qposadr[j]] = 0.0
    mujoco.mj_forward(m, d)
    e0 = mujoco.mj_geomDistance(m, d, g1, g2, 0.5, ft)
    print(f"         OUV_0 a q=0 : {e0 * 1000:.2f} mm  "
          f"(banc actuel 45.88)")
    print(f"         plage : {min(x[3] for x in ech) * 1000:.2f} a "
          f"{max(x[3] for x in ech) * 1000:.2f} mm  (banc actuel 0 a 94.88)")
    print(f"         butees : {np.round(qs0, 4).tolist()}  "
          f"(banc actuel -0.023 a 0.0245)")

# ------------------------------------------ vrai centre de serrage --------
titre("centre de serrage reel, et pos a ecrire dans le site tcp")
for c in COTES:
    js = sorted(fingers.get(c, []))
    g1 = geoms_de(f"{c}_dex1_finger_link_1")
    g2 = geoms_de(f"{c}_dex1_finger_link_2")
    w = IDB(f"{c}_wrist_yaw_link")
    if len(js) != 2 or not g1 or not g2 or w < 0:
        print(f"  {c:6} impossible")
        continue
    g1, g2, ft = g1[0], g2[0], np.zeros(6)
    repos()
    for j in js:                      # mi-course, pince a demi ouverte
        lo, hi = m.jnt_range[j]
        d.qpos[m.jnt_qposadr[j]] = (lo + hi) / 2.0
    mujoco.mj_forward(m, d)
    mujoco.mj_geomDistance(m, d, g1, g2, 0.5, ft)
    mil = (ft[:3] + ft[3:]) / 2.0
    R, p = d.xmat[w].reshape(3, 3), d.xpos[w]
    loc = R.T @ (mil - p)
    print(f"  {c:6} centre de serrage dans {c}_wrist_yaw_link : "
          f"pos=\"{loc[0]:.4f} {loc[1]:.4f} {loc[2]:.4f}\"   (banc actuel "
          f"0.1615 0 0)")
    s = IDS(f"{c}_tcp")
    if s >= 0:
        ecart = (d.site_xpos[s] - mil) * 1000
        print(f"         site {c}_tcp existant : ecart au centre de serrage "
              f"{np.round(ecart, 1)} mm, norme {np.linalg.norm(ecart):.1f} mm")
    # conventions d'axes attendues par ik.AX_DOIGTS
    ax_mors = R.T @ (d.xaxis[js[0]] if hasattr(d, "xaxis")
                     else R @ m.jnt_axis[js[0]])
    vers = loc / (np.linalg.norm(loc) or 1.0)
    print(f"         axe d'ouverture des mors dans le poignet : "
          f"{np.round(ax_mors / (np.linalg.norm(ax_mors) or 1), 3)}  (attendu +-y)")
    print(f"         poignet vers centre de serrage : {np.round(vers, 3)}  "
          "(attendu +x, sinon le site tcp a besoin d'un quat)")

# ----------------------------------------------------------- keyframes ----
titre(f"keyframes ({m.nkey})")
for k in range(m.nkey):
    print(f"  {k} {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) or '(sans nom)'}"
          f"  qpos={m.key_qpos[k].size} ctrl={m.key_ctrl[k].size}")
if m.nkey == 0:
    print("  AUCUNE. Tout le banc fait mj_resetDataKeyframe(M, D, 0) : "
          "il en faut une.")

# ------------------------------------------------- repere du plateau -----
titre("repere ou le plateau est accroche")
repos()
for n in ("torso_link", "pelvis"):
    b = IDB(n)
    if b >= 0:
        print(f"  {n:12} monde pos={np.round(d.xpos[b], 4)} "
              f"rot diag={np.round(np.diag(d.xmat[b].reshape(3, 3)), 3)}")
print("  PLATEAU pos=(0.20, 0.0, -0.13) est exprime dans ce repere.")
print("\n=== fin")

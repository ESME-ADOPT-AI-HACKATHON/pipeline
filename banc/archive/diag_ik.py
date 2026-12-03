"""Mesure la qualite des poses produites par l'IK, sans simuler la physique.

    python3 diag_ik.py [objet ...]

Ne juge pas la prise, juge le bras. Colonnes :

  ik_mm     erreur de position maxi sur le chemin
  ori_deg   erreur d'orientation maxi sur le chemin
  sat       nombre de couples (pose, articulation) a moins de 2 deg d'une butee
  saut_deg  plus grand ecart articulaire entre deux poses consecutives
            (au-dela de 30 deg le solveur a change de branche)
  roll_deg  amplitude balayee par wrist_roll, signature de la torsion du poignet
  yaw_deg   amplitude balayee par shoulder_yaw
  dev_deg   ecart maxi a la posture nominale du bras, norme sur les 7 axes
"""
import sys
import numpy as np
import mujoco
import tars as T

M = T.M
LBL = ("ik_mm", "ori_deg", "sat", "saut_deg", "roll_deg", "yaw_deg", "dev_deg")


def noms_bras(side):
    return [T.njn(j) for j in T.BRAS[side]]


def analyse(cible):
    pl = T.plan(cible)
    if not pl["ok"]:
        return None, pl
    side = pl["side"]
    J = T.BRAS[side]
    qa = np.array([M.jnt_qposadr[j] for j in J])
    lo, hi = M.jnt_range[J, 0], M.jnt_range[J, 1]
    lim = M.jnt_limited[J].astype(bool)
    qnom = np.array([M.key_qpos[0][a] for a in qa])
    Q = np.array([[p[T.ACT[j]] for j in J] for p in pl["poses"]])
    marge = np.minimum(Q - lo, hi - Q)
    sat = int(np.sum((marge < np.radians(2.0)) & lim))
    saut = float(np.degrees(np.abs(np.diff(Q, axis=0)).max())) if len(Q) > 1 else 0.0
    nm = noms_bras(side)

    def amp(key):
        idx = [i for i, n in enumerate(nm) if key in n]
        return float(np.degrees(np.ptp(Q[:, idx[0]]))) if idx else float("nan")

    dev = float(np.degrees(np.abs(Q - qnom).max()))
    return dict(zip(LBL, (pl["err"] * 1000.0, float(np.degrees(pl["erro"])),
                          sat, saut, amp("wrist_roll"),
                          amp("shoulder_yaw"), dev))), pl


if __name__ == "__main__":
    cibles = [a for a in sys.argv[1:] if not a.startswith("-")] or list(T.DIAM)
    print("articulations du bras droit :", ", ".join(noms_bras("right")))
    print()
    print(f"{'objet':11}{'bras':7}" + "".join(f"{k:>10}" for k in LBL))
    for c in cibles:
        r, pl = analyse(c)
        if r is None:
            print(f"{c:11}{pl['side']:7}{pl['etat']:>70}")
            continue
        print(f"{c:11}{pl['side']:7}" + "".join(
            f"{r[k]:>10.1f}" if isinstance(r[k], float) else f"{r[k]:>10d}"
            for k in LBL))

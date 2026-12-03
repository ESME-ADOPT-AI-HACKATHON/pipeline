import mujoco, numpy as np, sys
from gtools import m, d, jn

SIDE = sys.argv[1] if len(sys.argv) > 1 else "right"
FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
FJ = [j for j in range(m.njnt) if f"{SIDE}_hand" in jn(j)
      and any(k in jn(j) for k in FLEX)]

def geom_de(corps):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, corps)
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]][0]

GT = geom_de(f"{SIDE}_hand_thumb_2_link")
GI = geom_de(f"{SIDE}_hand_index_1_link")
GM = geom_de(f"{SIDE}_hand_middle_1_link")
WID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{SIDE}_wrist_yaw_link")

print(f"{'frac':>6}{'ouverture_mm':>14}{'tcp_x':>9}{'tcp_y':>9}{'tcp_z':>9}")
for frac in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    mujoco.mj_resetDataKeyframe(m, d, 0)
    for j in FJ:
        lo, hi = m.jnt_range[j]
        d.qpos[m.jnt_qposadr[j]] = frac * (lo if abs(lo) > abs(hi) else hi)
    mujoco.mj_forward(m, d)
    R, p = d.xmat[WID].reshape(3, 3), d.xpos[WID]
    loc = lambda g: R.T @ (d.geom_xpos[g] - p)
    t, f = loc(GT), (loc(GI) + loc(GM)) / 2
    tcp = (t + f) / 2
    print(f"{frac:6.2f}{np.linalg.norm(t-f)*1000:14.1f}"
          f"{tcp[0]:9.4f}{tcp[1]:9.4f}{tcp[2]:9.4f}")

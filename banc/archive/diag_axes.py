import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
bp = lambda n: d.xpos[bid(n)].copy()
bR = lambda n: d.xmat[bid(n)].reshape(3, 3).copy()
for s in ("left", "right"):
    w = f"{s}_wrist_yaw_link"; R, p = bR(w), bp(w)
    loc = lambda n: R.T @ (bp(n) - p)
    mid, idx, th = loc(f"{s}_hand_middle_1_link"), loc(f"{s}_hand_index_1_link"), loc(f"{s}_hand_thumb_2_link")
    print(f"{s}: middle {np.round(mid,3)}  index {np.round(idx,3)}  thumb {np.round(th,3)}")
    ad = (mid + idx) / 2; ad /= np.linalg.norm(ad)
    af = th - (mid + idx) / 2; af /= np.linalg.norm(af)
    print(f"   axe doigts {np.round(ad,3)}   axe fermeture {np.round(af,3)}")

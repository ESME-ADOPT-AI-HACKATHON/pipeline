import mujoco, mujoco.viewer, numpy as np, ik, sys, time
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
jn = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
ACT = {m.actuator_trnid[a, 0]: a for a in range(m.nu)}
FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
OBJ = ("bistouri", "gaze", "garrot", "flacon")
bp = lambda n: d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)].copy()
sp = lambda n: d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)].copy()

def main_act(side):
    out = []
    for j in range(m.njnt):
        n = jn(j)
        if f"{side}_hand" in n and any(k in n for k in FLEX):
            lo, hi = m.jnt_range[j]
            out.append((ACT[j], lo if abs(lo) > abs(hi) else hi))
    return out

def cible(side, p):
    dd = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, dd, 0); mujoco.mj_forward(m, dd)
    js = ik.arm_joints(m, f"{side}_wrist_yaw_link")
    e, _ = ik.solve_ik3(m, dd, f"{side}_tcp", p, js)
    return {ACT[j]: float(dd.qpos[m.jnt_qposadr[j]]) for j in js}, e, js


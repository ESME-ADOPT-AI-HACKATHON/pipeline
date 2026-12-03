import mujoco, numpy as np
m = mujoco.MjModel.from_xml_path("scene_tars.xml"); d = mujoco.MjData(m)
an = lambda a: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or ""
print("nu", m.nu, " nkey", m.nkey)
for a in range(m.nu):
    if any(k in an(a) for k in ("left_shoulder_pitch", "left_elbow", "left_hand_index_0")):
        print(f"{an(a):28} gain={m.actuator_gaintype[a]} bias={m.actuator_biastype[a]} "
              f"gainprm={np.round(m.actuator_gainprm[a,:3],1)} "
              f"biasprm={np.round(m.actuator_biasprm[a,:3],1)} "
              f"ctrlr={np.round(m.actuator_ctrlrange[a],1)} "
              f"forcer={np.round(m.actuator_forcerange[a],1)}")
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
a = [i for i in range(m.nu) if "elbow" in an(i) and "left" in an(i)][0]
j = m.actuator_trnid[a, 0]; qa = m.jnt_qposadr[j]
q0 = float(d.qpos[qa])
d.ctrl[a] = 1.0
for _ in range(1000): mujoco.mj_step(m, d)
print(f"\ntest coude gauche: ctrl=1.0  qpos {q0:+.3f} -> {float(d.qpos[qa]):+.3f}")
print("ctrl keyframe du coude:", float(m.key_ctrl[0][a]))

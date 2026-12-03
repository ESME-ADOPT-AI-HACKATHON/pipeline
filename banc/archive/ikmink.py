import mujoco, numpy as np, mink, qpsolvers

SOLV = next((s for s in ("daqp", "quadprog", "osqp", "clarabel", "cvxopt")
             if s in qpsolvers.available_solvers), None)
assert SOLV, "aucun solveur QP, fais pip install daqp"

def repere(u):
    ax = np.asarray(u, float); ax /= np.linalg.norm(ax)
    az = np.array([0.0, 0.0, 1.0]) - np.dot(np.array([0.0, 0.0, 1.0]), ax) * ax
    az /= np.linalg.norm(az)
    return np.column_stack([ax, np.cross(az, ax), az])

def resoudre(m, side, js, p, u=None, iters=400, dt=0.01, dmin=0.015):
    cfg = mink.Configuration(m)
    cfg.update_from_keyframe("stand")
    q0 = cfg.q.copy()
    qa = [m.jnt_qposadr[j] for j in js]
    fige = np.ones(m.nq, bool); fige[qa] = False
    t = mink.FrameTask(frame_name=f"{side}_tcp", frame_type="site",
                       position_cost=1.0, orientation_cost=0.0 if u is None else 0.5,
                       lm_damping=1.0)
    R = np.eye(3) if u is None else repere(u)
    t.set_target(mink.SE3.from_rotation_and_translation(
        mink.SO3.from_matrix(R), np.asarray(p, float)))
    po = mink.PostureTask(m, cost=1e-2); po.set_target_from_configuration(cfg)
    bras = mink.get_subtree_geom_ids(m, m.body(f"{side}_shoulder_pitch_link").id)
    obst = (mink.get_subtree_geom_ids(m, m.body("plateau").id)
            + mink.get_subtree_geom_ids(m, m.body("ceinture").id))
    lim = [mink.ConfigurationLimit(model=m),
           mink.CollisionAvoidanceLimit(model=m, geom_pairs=[(bras, obst)],
                                        minimum_distance_from_collisions=dmin,
                                        collision_detection_distance=0.12)]
    for _ in range(iters):
        v = mink.solve_ik(cfg, [t, po], dt, SOLV, limits=lim)
        cfg.integrate_inplace(v, dt)
        q = cfg.q.copy(); q[fige] = q0[fige]; cfg.update(q)
    e = t.compute_error(cfg)
    return cfg.q.copy(), float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

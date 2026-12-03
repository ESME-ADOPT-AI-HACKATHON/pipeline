import mujoco
m = mujoco.MjModel.from_xml_path("scene_tars.xml")
TY = {0:"plane",1:"hfield",2:"sphere",3:"capsule",4:"ellips",5:"cylind",6:"box",7:"mesh"}
bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}"

print(f"{'corps':30} {'type':7} ctype conaff group")
for i in range(m.ngeom):
    b = bn(m.geom_bodyid[i])
    if any(k in b for k in ("thumb", "index", "middle", "hand", "wrist", "ankle")):
        print(f"{b:30} {TY[m.geom_type[i]]:7} {m.geom_contype[i]:5d} "
              f"{m.geom_conaffinity[i]:6d} {m.geom_group[i]:5d}")

act = sum(1 for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i])
print(f"\ngeoms total {m.ngeom}, dont actifs en collision {act}")

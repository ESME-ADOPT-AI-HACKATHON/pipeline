#!/usr/bin/env python3
"""Remplace les mains Dex3-1 par les pinces Dex1-1 officielles dans g1_tars.xml.

    python3 patch_dex1.py g1_tars.xml

Bloc repris de lerobot/unitree-g1-mujoco (assets/g1_29dof_with_grippers.xml),
inerties et meshes d'origine. Trois ajouts par rapport a l'amont :

  - un site {cote}_tcp dans wrist_yaw_link, a 0.1615 m, soit le grasp_site
    officiel exprime dans le repere qu'attend tars.py (SITE lit site_pos, qui
    est relatif au corps portant le site : le mettre dans la pince casserait
    tout le planificateur).
  - des actionneurs en position a la place des <motor> en effort de l'amont,
    parce que executer() ecrit des consignes de position.
  - les cinq meshes de la pince declares dans <asset>.

Mesures faites sur ces meshes : ouverture = 2q + 45.88 mm, de 0 a 94.9 mm ;
mors de 29 mm d'epaisseur sur 66 mm de long ; 74 mm d'engagement avant que le
corps de la pince n'arrive au niveau d'une cloison ; contact sur un cylindre
place au TCP exactement quand l'ouverture nominale egale le diametre, a
0.4 mm pres, sur toute la plage 15 a 80 mm.

Raideurs calibrees par essai de prise et levee, 25 a 60 mm de diametre :
actionneurs kp = 40000 N/m, et surtout contacts raidis sur les mors,
solref 0.004 1 et solimp 0.95 0.99 0.001. Avec les contacts par defaut la
pince enfonce les mors dans l'objet sans le tenir et le lache a la levee.
C'est la raideur de contact qui commande, pas celle de l'actionneur.

Sauvegarde dans g1_tars.xml.dex3. Refuse d'ecrire si le fichier ne contient
pas exactement ce qui est attendu.
"""
import re, shutil, sys
import xml.etree.ElementTree as ET

TCP = 0.1615            # site de prise, repere wrist_yaw
Q_REPOS = 0.0           # 45.9 mm d'ouverture au repos
QMIN, QMAX = -0.023, 0.0245
COTES = ("left", "right")
MESHES = ["Dex1_base_link.STL", "Dex1_finger_link_1.STL", "Dex1_finger_link_2.STL",
          "dex1_col_1.stl", "dex1_col_2.stl"]

PINCE = """
<body name="{S}_dex1_base_link" pos="0.0415 0 0">
  <inertial pos="0.043853 -0.0001306 1.4003E-05" mass="0.19138" fullinertia="7.4842E-05 5.861E-05 3.9364E-05 1.6252E-07 -8.0516E-09 -3.5931E-08"/>
  <body name="{S}_dex1_finger_link_1">
    <inertial pos="0.073453 -0.011173 0.0086355" mass="0.086783" fullinertia="2.5583E-05 1.4549E-05 3.6013E-05 5.1557E-07 -6.3178E-07 7.8542E-08"/>
    <geom name="{S}_dex1_finger_1_visual" type="mesh" mesh="Dex1_finger_link_1" group="2" contype="0" conaffinity="0" density="0" rgba="0.41176 0.41176 0.41176 1"/>
    <geom name="{S}_dex1_finger_1_collision" type="mesh" mesh="dex1_col_1" group="3" friction="2 0.05 0.002" condim="6" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="0.25 0.25 0.25 1"/>
    <joint name="{S}_dex1_finger_joint_1" type="slide" axis="0 -1 0" range="-0.023 0.0245" damping="0.2" armature="0.001" limited="true"/>
  </body>
  <body name="{S}_dex1_finger_link_2">
    <inertial pos="0.073453 0.011173 -0.0086355" mass="0.086783" fullinertia="2.5583E-05 1.4549E-05 3.6013E-05 -5.1557E-07 6.3178E-07 7.8542E-08"/>
    <geom name="{S}_dex1_finger_2_visual" type="mesh" mesh="Dex1_finger_link_2" group="2" contype="0" conaffinity="0" density="0" rgba="0.89804 0.91765 0.92941 1"/>
    <geom name="{S}_dex1_finger_2_collision" type="mesh" mesh="dex1_col_2" group="3" friction="2 0.05 0.002" condim="6" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="0.25 0.25 0.25 1"/>
    <joint name="{S}_dex1_finger_joint_2" type="slide" axis="0 1 0" range="-0.023 0.0245" damping="0.2" armature="0.001" limited="true"/>
  </body>
  <geom name="{S}_dex1_base_visual" type="mesh" mesh="Dex1_base_link" group="2" contype="0" conaffinity="0" density="0" rgba="0.79216 0.81961 0.93333 1"/>
  <geom name="{S}_dex1_base_collision" type="mesh" mesh="Dex1_base_link" group="3" friction="2 0.05 0.002" condim="6" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="0.25 0.25 0.25 1"/>
</body>
"""

LARG = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}


def articulations(racine):
    """Articulations dans l'ordre du document, qui est l'ordre de qpos."""
    out = []
    for e in racine.find("worldbody").iter():
        if e.tag == "freejoint":
            out.append((e.get("name") or "_free", 7))
        elif e.tag == "joint":
            out.append((e.get("name") or "_sans_nom", LARG[e.get("type", "hinge")]))
    return out


def remap(ancien, avant, apres, defaut):
    """Reconstruit un vecteur par nom. La queue en trop, les corps libres des
    objets definis dans les autres fichiers, est conservee telle quelle."""
    vals, i = {}, 0
    for nom, w in avant:
        vals[nom] = ancien[i:i + w]; i += w
    queue = ancien[i:]
    neuf = []
    for nom, w in apres:
        neuf += vals[nom] if nom in vals else [str(defaut(nom))] * w
    return neuf + queue, len(queue)


def main(chemin):
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    arbre = ET.parse(chemin, parser=parser)
    rac = arbre.getroot()
    rapport = []
    art_avant = articulations(rac)
    act_avant = [a.get("name") for a in rac.find("actuator") if a.tag is not ET.Comment]

    # --- meshes de la pince ---------------------------------------------
    ass = rac.find("asset")
    if ass is None:
        sys.exit("ARRET : pas de section <asset>")
    deja = {e.get("file") for e in ass.findall("mesh")}
    for f in MESHES:
        if f not in deja:
            ass.append(ET.fromstring(f'<mesh file="{f}"/>'))
    rapport.append(f"  meshes : {len(MESHES) - len(deja & set(MESHES))} ajoutes dans <asset>")

    # --- corps de main, geoms de paume, site tcp -------------------------
    for s in COTES:
        p = [b for b in rac.iter("body") if b.get("name") == f"{s}_wrist_yaw_link"]
        if len(p) != 1:
            sys.exit(f"ARRET : {len(p)} corps {s}_wrist_yaw_link, attendu 1")
        p = p[0]
        n = 0
        for doigt in ("thumb_0", "middle_0", "index_0"):
            for b in list(p.findall("body")):
                if b.get("name") == f"{s}_hand_{doigt}_link":
                    p.remove(b); n += 1
        if n != 3:
            sys.exit(f"ARRET : {n} doigts retires cote {s}, attendu 3")
        g = [e for e in list(p) if e.tag == "geom" and e.get("mesh") == f"{s}_hand_palm_link"]
        for e in g:
            p.remove(e)
        for e in [e for e in list(p) if e.tag == "site" and e.get("name") == f"{s}_tcp"]:
            p.remove(e)
        p.append(ET.fromstring(
            f'<site name="{s}_tcp" pos="{TCP} 0 0" size="0.012" group="0" rgba="0 1 1 1"/>'))
        p.append(ET.fromstring(PINCE.format(S=s)))
        rapport.append(f"  {s:6} : 3 doigts et {len(g)} geoms de paume retires, pince + tcp poses")

    # --- actionneurs ------------------------------------------------------
    act = rac.find("actuator")
    for a in [a for a in list(act) if "_hand_" in (a.get("joint") or a.get("name") or "")]:
        act.remove(a)
    for s in COTES:
        for i in (1, 2):
            act.append(ET.fromstring(
                f'<position name="{s}_dex1_finger_{i}" joint="{s}_dex1_finger_joint_{i}" '
                f'ctrlrange="{QMIN} {QMAX}" kp="40000" kv="120" forcerange="-120 120"/>'))

    # --- keyframe ---------------------------------------------------------
    art_apres = articulations(rac)
    act_apres = [a.get("name") for a in rac.find("actuator") if a.tag is not ET.Comment]
    rapport.append(f"  articulations : {len(art_avant)} -> {len(art_apres)} elements")
    rapport.append(f"  actionneurs   : {len(act_avant)} -> {len(act_apres)}")
    for kf in rac.iter("key"):
        for champ, av, ap, dft in (
                ("qpos", art_avant, art_apres,
                 lambda n: Q_REPOS if "dex1_finger" in n else 0),
                ("ctrl", [(a, 1) for a in act_avant], [(a, 1) for a in act_apres],
                 lambda n: Q_REPOS if "dex1_finger" in n else 0)):
            if not kf.get(champ):
                continue
            vieux = kf.get(champ).split()
            v, nq = remap(vieux, av, ap, dft)
            kf.set(champ, " ".join(str(x) for x in v))
            rapport.append(f"  keyframe {champ} : {len(vieux)} -> {len(v)}"
                           + (f", dont {nq} en queue (corps libres)" if nq else ""))

    shutil.copy(chemin, chemin + ".dex3")
    ET.indent(arbre, space="  ")
    arbre.write(chemin, encoding="utf-8", xml_declaration=False)
    print(f"patch applique, sauvegarde dans {chemin}.dex3")
    print("\n".join(rapport))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "g1_tars.xml")

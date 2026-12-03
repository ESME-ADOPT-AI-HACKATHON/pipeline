#!/usr/bin/env python3
"""Bascule le banc T.A.R.S.-Med du G1 29 ddl vers le G1-D de l'equipe.

    python3 patch_g1d.py [chemin/vers/g1_dex1.xml]

defaut : ~/thomas_src/thomas-main/models/g1_dex1.xml

Principe : on garde le NOM g1_tars.xml. build_scene.gen_keyframe l'ecrit en
dur, scene_tars.xml l'inclut, et aucun fichier Python n'a donc a changer de
chemin. Le contenu devient le modele G1-D, plus le plateau et une keyframe.

Ce qui est fait
---------------
1. lien meshes_g1d vers les maillages du depot thomas, et meshdir qui pointe
   dessus. Les STL ne sont pas copies.
2. <include file="plateau.xml" /> dans torso_link, exactement comme l'ancien
   modele. PLATEAU pos=(0.20, 0, -0.13) est dans ce repere, donc le plateau
   garde sa position relative au torse au micron.
3. une keyframe "stand", absente du modele d'origine, alors que tout le banc
   fait mj_resetDataKeyframe(M, D, 0) et que executer lit M.key_ctrl[0].
4. scene_tars.xml : le corps mocap harness et le weld sur pelvis sautent. Le
   G1-D n'a pas de pelvis et son torse est deja fixe par construction, donc
   plus rien a souder.
5. config.py : PINCE, PRISE["serrage"], PILOTE_MAIN, QPOS_ROBOT.
6. mains.py : un pilote Dex1dMujoco, parce que la pince du G1-D ne se commande
   pas comme celle de l'ancien bloc.

Pourquoi un nouveau pilote et pas une retouche
----------------------------------------------
Trois differences mesurees par sonde_g1d.py sur le modele de l'equipe :

  - UN SEUL actionneur par pince, {cote}_gripper, sur finger_joint_1. Le mors 2
    suit par une contrainte d'egalite jointe. Dex1Mujoco exigeait un actionneur
    par mors et levait un KeyError au chargement.
  - q = 0 est pince FERMEE et non 45.9 mm d'ouverture. L'ouverture vaut 2q,
    course 0 a 0.041, soit 0 a 81.97 mm mesures sur les pads, contre 94.88.
  - la sur-fermeture passe par le ctrlrange, qui descend a -0.03 sous la butee
    basse du joint. Q_MIN est donc la borne de COMMANDE, pas celle du joint,
    sinon les consignes de serrage sont ecretees.

Le reste du pilote est herite tel quel : q_de, mesure, serrer_a, plage et
geometrie sont deja ecrits en fonction de ces quatre constantes.

Consequences a connaitre
------------------------
  - ouverture maxi 82 mm au lieu de 95 : les quatre cases qui plafonnaient a
    95 retombent a 82 et leurs cylindres de test se redimensionnent. C'est
    build_scene.py qui le fait, il faut le relancer.
  - PRISE["serrage"] = 0.021 valait 2 mm de sur-fermeture sur 94.88 mm. Sur
    81.94 mm il faut 0.0244 pour les memes 2 mm.
  - la ceinture n'est plus incluse : elle etait dans le pelvis, qui n'existe
    plus. Aucune case ne s'en sert, build_scene continue d'ecrire le fichier
    sans que personne le lise.
  - le modele a gravcomp="1" sur tous les corps de bras : la gravite est
    compensee, donc le flechissement statique du bras n'est plus une cause
    candidate du defaut de visee.
  - le mors 2 suit par une egalite a solref "0.005 1", donc souple : sous
    charge il retarde et le centre de fermeture se decale. C'est a regarder
    avec la bille magenta de voir_traj.py --physique.

Sauvegardes en .avant_g1d. Refuse d'ecrire si un ancrage manque.
"""
import os
import pathlib
import re
import sys

ICI = pathlib.Path.cwd()
DEFAUT = pathlib.Path.home() / "thomas_src/thomas-main/models/g1_dex1.xml"

# Mesures de sonde_g1d.py sur g1_dex1.xml. Seuls ouverture_max, jeu et
# mors_hors_tout servent au calcul (build_scene.geom_case), le reste documente.
#   ouverture(q) = 2q, de 0 a 81.97 mm, ajustement exact a 0.001 mm
#   pads de mors : boites 66 x 15.1 x 29 mm (size 0.033 0.00755 0.0145)
#   centre de serrage reel a 0.1518 m dans wrist_yaw, site tcp a 0.3 mm
PINCE = '''PINCE = dict(q_min=-0.03, q_max=0.041, ouverture_0=0.0,
             ouverture_max=0.08194, mors_epaisseur=0.029, mors_hors_tout=0.0302,
             mors_longueur=0.066, engagement=0.074, jeu=0.004)
'''

# left arm 7, left fingers 2, right arm 7, right fingers 2, dans l'ordre de
# l'arbre des corps. Bras le long du corps, comme l'ancienne keyframe.
# Doigts a mi-course, soit 41 mm : q = 0 serait pince fermee sur ce modele.
Q_BRAS_G = "0.2 0.2 0 1.28 0 0 0"
Q_BRAS_D = "0.2 -0.2 0 1.28 0 0 0"
Q_DOIGT = "0.0205"
QPOS_ROBOT = f"{Q_BRAS_G} {Q_DOIGT} {Q_DOIGT} {Q_BRAS_D} {Q_DOIGT} {Q_DOIGT}"
# ordre des actionneurs : 7 bras gauche, left_gripper, 7 bras droit, right_gripper
CTRL = f"{Q_BRAS_G} {Q_DOIGT} {Q_BRAS_D} {Q_DOIGT}"

PILOTE = '''

class Dex1dMujoco(Dex1Mujoco):
    """Pince Dex1-1 du modele G1-D de l'equipe, models/g1_dex1.xml.

    Trois differences avec le bloc Dex1 de mujoco_menagerie, toutes mesurees
    par sonde_g1d.py :

      - un seul actionneur par pince, {cote}_gripper, sur finger_joint_1. Le
        mors 2 suit par une contrainte d'egalite jointe, polycoef "0 1 0 0 0"
        et solref "0.005 1".
      - q = 0 est pince FERMEE, pas 45.9 mm d'ouverture. L'ouverture vaut 2q,
        course du joint 0 a 0.041, soit 0 a 81.97 mm.
      - la sur-fermeture passe par le ctrlrange, qui descend a -0.03 sous la
        butee basse du joint. Q_MIN est la borne de COMMANDE et non celle du
        joint : avec 0, toute consigne de serrage serait ecretee et la pince
        ne serrerait jamais.

    Rien d'autre a reecrire : q_de, mesure, serrer_a, plage et geometrie de
    Dex1Mujoco sont deja ecrits en fonction de ces quatre constantes. Avec
    OUV_0 = 0, q_de rend bien ouverture/2.
    """

    nom = "dex1d_mujoco"
    OUV_0 = 0.0              # ouverture a q = 0 : pince fermee
    OUV_MAX = 0.08194        # mesure sur les pads, 81.97 mm
    Q_MIN, Q_MAX = -0.03, 0.041   # bornes de COMMANDE, pas du joint
'''

VIEUX_ACT = """        self.act = [act[j] for j in self.joints]
        self.qadr = [m.jnt_qposadr[j] for j in self.joints]
        self.poignet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                         f"{side}_wrist_yaw_link")
        self.tcp = m.site_pos[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")].copy()"""

NEUF_ACT = """        # Un mors peut n'avoir aucun actionneur et suivre l'autre par une
        # contrainte d'egalite, c'est le cas du G1-D : on ne garde que les
        # actionneurs qui existent au lieu de lever un KeyError.
        self.act = [act[j] for j in self.joints if j in act]
        assert self.act, f"aucun actionneur de pince cote {side}"
        self.qadr = [m.jnt_qposadr[j] for j in self.joints]
        self.poignet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                         f"{side}_wrist_yaw_link")
        self.tcp = m.site_pos[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")].copy()"""


def texte(vieux, neuf, s, quoi):
    if s.count(vieux) != 1:
        sys.exit(f"{quoi} : ancrage trouve {s.count(vieux)} fois au lieu d'une")
    return s.replace(vieux, neuf, 1)


def un(motif, neuf, s, quoi, dr=0):
    s2, n = re.subn(motif, neuf.replace("\\", "\\\\"), s, count=1, flags=dr)
    if n != 1:
        sys.exit(f"{quoi} : {n} remplacement au lieu de 1")
    return s2


def main():
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else DEFAUT).expanduser()
    if not src.exists():
        sys.exit(f"{src} introuvable. Donner le chemin de g1_dex1.xml en argument.")
    mesh_src = src.parent / "meshes"
    if not mesh_src.is_dir():
        sys.exit(f"{mesh_src} introuvable : les maillages doivent etre a cote du XML")
    for f in ("g1_tars.xml", "scene_tars.xml", "config.py", "mains.py",
              "plateau.xml", "build_scene.py"):
        if not (ICI / f).exists():
            sys.exit(f"{f} introuvable : lancer depuis le dossier mujoco de PC-simu")

    x = src.read_text()
    if "dex1d_mujoco" in (ICI / "mains.py").read_text():
        sys.exit("deja greffe, rien a faire")

    # 1. lien vers les maillages, sans les copier -----------------------------
    lien = ICI / "meshes_g1d"
    if not lien.exists():
        os.symlink(mesh_src.resolve(), lien)
        print(f"lien meshes_g1d -> {mesh_src.resolve()}")
    else:
        print(f"meshes_g1d existe deja, laisse tel quel")

    # 2. le modele devient g1_tars.xml ---------------------------------------
    x = texte('meshdir="meshes"', 'meshdir="meshes_g1d"', x, "meshdir")
    m = re.search(r'( *)<body name="torso_link"[^>]*>\n', x)
    if m is None:
        sys.exit("body torso_link introuvable dans le modele")
    ind = m.group(1) + "  "
    x = (x[:m.end()] + f'{ind}<include file="plateau.xml" />\n' + x[m.end():])

    # 3. keyframe : QPOS_ROBOT puis les 9 corps libres de objets.xml ---------
    nlib = (ICI / "objets.xml").read_text().count("<freejoint")
    qpos = QPOS_ROBOT + " " + " ".join(["0.6 0.0 1.5 1 0 0 0"] * nlib)
    x = texte("</mujoco>",
              "  <keyframe>\n"
              f'    <key name="stand" qpos="{qpos}" ctrl="{CTRL}" />\n'
              "  </keyframe>\n</mujoco>", x, "fin du modele")

    # 4. scene_tars.xml : plus de pelvis, donc plus de weld ------------------
    sc = (ICI / "scene_tars.xml").read_text()
    sc = un(r'\n *<body name="harness"[^\n]*/>', "", sc, "corps harness")
    # Le modele de l'equipe apporte son propre sol texture, ses lumieres et
    # deux cameras "front" et "side", utiles pour les videos. On retire donc
    # ceux de scene_tars.xml, sinon le nom de geom "floor" est en double et le
    # modele refuse de compiler.
    sc = un(r'\n *<light pos="0 0 2.5"[^\n]*/>', "", sc, "lumiere de la scene")
    sc = un(r'\n *<geom name="floor"[^\n]*/>', "", sc, "sol de la scene")
    sc = un(r'\n *<equality>.*?</equality>\n', "\n", sc, "weld sur pelvis",
            dr=re.S)

    # 5. config.py -----------------------------------------------------------
    cf = (ICI / "config.py").read_text()
    cf = un(r'PINCE = dict\(.*?\)\n', PINCE, cf, "PINCE", dr=re.S)
    cf = texte('serrage=0.021', 'serrage=0.0244', cf, "PRISE serrage")
    cf = texte('PILOTE_MAIN = "dex1_mujoco"', 'PILOTE_MAIN = "dex1d_mujoco"',
               cf, "PILOTE_MAIN")
    cf = un(r'QPOS_ROBOT = \(.*?\)\n',
            f'QPOS_ROBOT = "{QPOS_ROBOT}"\n', cf, "QPOS_ROBOT", dr=re.S)
    cf = texte('# Keyframe "stand" du G1 : base libre 7, jambes et taille 15, '
               'bras gauche 7,\n# pince gauche 2, bras droit 7, pince droite 2. '
               "Les pinces sont au repos,\n# q = 0, soit 45.9 mm d'ouverture. "
               'Ne pas modifier a la main.',
               '# Keyframe "stand" du G1-D : bras gauche 7, pince gauche 2, bras\n'
               '# droit 7, pince droite 2, soit 18 ddl. Ni base libre, ni jambes,\n'
               '# ni taille : le torse du G1-D est fixe par construction. Les\n'
               '# pinces sont a mi-course, 41 mm : sur ce modele q = 0 est pince\n'
               '# FERMEE. Ne pas modifier a la main.', cf, "commentaire keyframe")

    # 6. mains.py ------------------------------------------------------------
    mn = (ICI / "mains.py").read_text()
    mn = texte(VIEUX_ACT, NEUF_ACT, mn, "construction de self.act")
    mn = texte('\n\nclass Dex1Dds(Dex1Mujoco):', PILOTE
               + '\n\nclass Dex1Dds(Dex1Mujoco):', mn, "insertion du pilote")
    mn = texte("PILOTES = {Dex3Mujoco.nom: Dex3Mujoco, Dex3Dds.nom: Dex3Dds,\n"
               "           Dex1Mujoco.nom: Dex1Mujoco, Dex1Dds.nom: Dex1Dds}",
               "PILOTES = {Dex3Mujoco.nom: Dex3Mujoco, Dex3Dds.nom: Dex3Dds,\n"
               "           Dex1Mujoco.nom: Dex1Mujoco, Dex1Dds.nom: Dex1Dds,\n"
               "           Dex1dMujoco.nom: Dex1dMujoco}", mn, "PILOTES")

    for f, s in (("g1_tars.xml", x), ("scene_tars.xml", sc),
                 ("config.py", cf), ("mains.py", mn)):
        p = ICI / f
        (ICI / (f + ".avant_g1d")).write_text(p.read_text())
        p.write_text(s)
    print("G1-D en place.")
    print(f"  g1_tars.xml      modele de l'equipe + plateau + keyframe "
          f"({len(qpos.split())} qpos, {len(CTRL.split())} ctrl)")
    print("  scene_tars.xml   harness, weld, sol et lumiere retires")
    print("  config.py        PINCE, serrage, PILOTE_MAIN, QPOS_ROBOT")
    print("  mains.py         pilote dex1d_mujoco")
    print("\nA lancer dans l'ordre :")
    print("  python3 mains.py          # charge la scene, sort les ouvertures")
    print("  python3 build_scene.py    # replateau, cylindres a 82 mm, cases.json")
    print("  python3 voir_traj.py --muet   # les 9 cases, erreurs d'IK")


if __name__ == "__main__":
    main()

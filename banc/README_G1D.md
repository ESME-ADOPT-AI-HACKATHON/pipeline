# Banc de préhension sur G1-D

Le banc tournait sur un G1 29 DDL bipède. Il tourne maintenant sur le **G1-D**,
le buste sur base roulante, avec deux pinces Dex1-1. Les objets médicaux
modélisés par le pôle objets remplacent quatre des neuf cylindres de test.

## Mise en place sur une machine neuve

Le modèle du robot vit dans le dépôt `ESME-ADOPT-AI-HACKATHON/thomas`. Ses
maillages ne sont pas dupliqués ici, un lien les désigne.

`$THOMAS` désigne partout la **racine** de ce dépôt, celle qui contient
`models/` et `objets/`. Un `git clone` la place directement ; une archive ZIP
téléchargée depuis GitHub ajoute un niveau `thomas-main/`, le chemin est alors
`~/thomas_src/thomas-main`.

```bash
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/thomas.git ~/thomas_src
export THOMAS=~/thomas_src
cd <ce dossier>
ln -s $THOMAS/models/meshes meshes_g1d
python3 mains.py          # doit sortir "pilote dex1d_mujoco, ouverture 81.9 mm"
```

Sans ce lien, rien ne charge : `g1_tars.xml` a `meshdir="meshes_g1d"`.

## Chaîne de génération

L'ordre compte, chaque étape lit la sortie de la précédente.

```bash
python3 build_scene.py                                  # plateau, cylindres, cases.json
PC_SIMU=$PWD python3 $THOMAS/objets/objets_medicaux.py  # objets modélisés
python3 fiches_objets.py                                # fiches_objets.json
```

`build_scene.py` écrit `plateau.xml`, `objets.xml`, `cases.json` et la keyframe
de `g1_tars.xml`. Le script du pôle objets écrit `objets_medicaux.xml`,
`g1_tars_medical.xml` et `scene_medicale.xml`, qui ne sont pas suivis ici parce
qu'ils se régénèrent. `fiches_objets.py` relève les points de prise sur la
scène générée et écrit `fiches_objets.json`, qui lui est suivi : le banc
fonctionne ainsi même sans le dépôt thomas à côté.

## Deux scènes

```bash
python3 voir_traj.py 5 --physique                           # cylindres de test
SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique  # objets modélisés
```

`SCENE` est lue par `tars.py`, défaut `scene_tars.xml`. Les cases modélisées
sont la 1 seringue, la 2 compresse, la 8 rouleau de sparadrap, la 9 ciseaux.

## Le mode --physique

`voir_traj.py` sans drapeau rejoue en `mj_forward` sur `qpos` : il montre le
plan, jamais ce que la physique en fait. Le défaut de visée à la fermeture est
entre les deux, donc invisible dans ce mode.

`--physique` rejoue la vraie saisie, par `tars.executer` inchangé, et pose
trois marqueurs. Bleu, le point de prise planifié. Cyan, le site `{côté}_tcp`.
Magenta, le milieu réel de l'entrefer des deux mors, mesuré par
`mj_geomDistance` sur les géoms de collision. La vue se fige à l'instant où la
pince commence à se fermer.

Cyan sur le bleu et magenta à côté, le TCP n'est pas le centre de serrage.
Cyan déjà à côté du bleu, la physique n'atteint pas la consigne.

`--libre` enlève l'arrêt, `--saut N` règle la finesse du rendu pendant
l'approche.

## Ce que la pince a changé

La Dex1-1 du G1-D ne se commande pas comme le bloc Dex1 de `mujoco_menagerie`,
d'où un pilote distinct `dex1d_mujoco` dans `mains.py`. Trois différences,
toutes mesurées sur le modèle par `sonde_g1d.py` :

- un seul actionneur par pince, `{côté}_gripper`, sur `finger_joint_1`. Le
  mors 2 suit par une contrainte d'égalité jointe, `solref="0.005 1"`.
- `q = 0` est pince **fermée**, pas 45,9 mm d'ouverture. L'ouverture vaut `2q`,
  course 0 à 0,041, soit 0 à 81,97 mm contre 94,88 auparavant.
- la sur-fermeture passe par le `ctrlrange`, qui descend à −0,03 sous la butée
  basse du joint.

`PRISE["serrage"]` est passé de 0,021 à 0,0244 : il valait 2 mm de
sur-fermeture sur 94,88 mm de course, il en vaut autant sur 81,94.

## Pourquoi dzg n'est pas nul sur les objets modélisés

Les mors descendent **33,3 mm sous le TCP**, mesure faite sur les coins des
géoms dans le repère du site. Les quatre objets modélisés sont plats et se
prennent entre 6 et 16 mm au-dessus du fond de leur case : amener le TCP à
cette hauteur enfoncerait les mors de 20 à 27 mm dans le plateau.

Les mors faisant 66 mm de long, `fiches_objets.py` remonte le TCP pour que leur
bout rase le fond avec 2 mm de garde, et la prise se fait avec leur partie
basse. C'est ce que `dzg` exprime, `plan_prise` faisant `pg = pos + [0,0,dzg]`.

Effet de bord utile : le rouleau de sparadrap, que le pôle objets donnait pour
impossible parce que son Ø35 dépasse les 33 mm d'ouverture utile de la case 8,
passe avec 3,9 mm de jeu de chaque côté. Les mors réels font 15,1 mm
d'épaisseur et non les 16 supposés.

## Outils de diagnostic

```bash
python3 sonde_g1d.py <modele.xml>      # noms, butées, loi d'ouverture, TCP réel
python3 diag_portee.py 8               # pourquoi un point de passage rate
```

`diag_portee.py` résout chaque point quatre fois, en chaîne, seul, sans
évitement de collision, et en chaîne sans évitement. Les quatre colonnes
séparent un problème de portée du bras, un problème d'enchaînement des
solutions, et un évitement de collision qui écarte la bonne solution.

## Valeurs à ne pas remettre

`TRANSIT = 0.20` fait rater les neuf levées sur le G1-D : la hauteur de levée
vaut fond du plateau plus `TRANSIT`, soit 0,921 m, hors de portée avec
l'orientation de prise imposée. La valeur de travail est **0,08**.

Les autres impasses mesurées sont dans la note de reprise du projet.

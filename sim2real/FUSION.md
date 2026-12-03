# Fusion des algorithmes de déplacement PC-simu dans sim2real

Ce document dit exactement ce qui a changé, ce qui a été vérifié, et ce qui ne
l'a pas été. À lire avant de lancer quoi que ce soit sur le robot.

## Principe retenu

Le pont DDS de `review-v4` n'est pas touché. Les limites de vitesse, les butées
articulaires, le dry-run par défaut, le fil 250 Hz, `safe_shutdown_return` et la
gestion de `rt/lowstate` muet sont inchangés. La raison est simple : `cyclonedds`
et `unitree-sdk2py` ne s'installent pas dans l'environnement où cette fusion a
été faite, donc cinq de vos six tests n'ont pas pu être rejoués. Ce qui n'est pas
testable n'est pas modifié.

Les deux comportements apportés sont donc des **options de lancement**. Sans
elles, la séquence est celle de la review, étape pour étape.

C'est vérifié, pas affirmé : les douze étapes des cases 7 et 9, leurs `q`, leurs
ouvertures de pince et leurs timeouts sont identiques au milliardième entre le
dépôt d'origine et celui-ci, à données égales.

## Ce qui a été ajouté

### `--tendre` : l'objet est tendu à la personne

Votre séquence reposait l'objet dans sa case : `Lift -> Lower -> Release ->
Retract`. Avec `--tendre` elle devient `Lift -> Present -> Handover ->
ClearReturn`. Le bras se tend devant le robot, tient la pose le temps qu'on
prenne l'objet, puis ouvre.

```
.venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 \
    --case 7 --tendre --attente 8 --envoyer
```

`--attente` est le maintien en secondes sur `Present`, 3 par défaut. Pendant ce
temps le fil 250 Hz republie la même consigne, donc la pose ne bouge pas. Passé
ce délai la pince s'ouvre : si personne n'a pris l'objet, il tombe.

### `--porter` : case virtuelle perfusion

Aucun objet, aucune case, le bras ne va jamais au plateau. Il se lève tendu
devant le robot, pince fermée, pour qu'on y accroche une poche.

```
.venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 \
    --porter right --attente 30 --envoyer
```

`--porter` et `--case` s'excluent.

### Les deux postures

Elles ne passent pas par l'IK. Ce sont des consignes articulaires fixes, comme
votre `q_clear`, dans `HANDOVER_POSTURES` et `CARRY_POSTURES` de
`ik_grasp_planner.py` :

| | épaule p. | épaule r. | épaule y. | coude | poignet r. | poignet p. | poignet y. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| handover | −1.10 | ∓0.30 | 0 | 0.60 | 0 | **1.00** | 0 |
| carry | −1.10 | ∓0.30 | 0 | 0.60 | 0 | **0.55** | 0 |

Elles ne diffèrent que par le poignet. Le roulis d'épaule change de signe entre
les deux bras, comme partout ailleurs chez vous.

Elles viennent d'un balayage de l'espace articulaire sur
`unitree_G1_D_plateau.xml`, en ne gardant que les postures à pénétration nulle,
puis en prenant la plus tendue. Résultat en repère torse :

```
handover   TCP (498, -187, 149) mm, axe des doigts a 27 deg sous l'horizontale
carry      TCP (524, -162, 236) mm, axe des doigts a l'horizontale
```

Le choix de postures fixes plutôt que d'IK est délibéré. Votre solveur n'a que
des graines « bras replié devant » : sur une cible à un demi-mètre il part en
collision, jusqu'à 400 mm de pénétration cumulée. Une posture fixe est
reproductible d'un lancement à l'autre et son chemin est validé par votre
`verify_trajectory_collision_free`, qui est le vrai filet.

### Une ligne dans le retour de sécurité

`Present` remet `in_cell` à `False`, au même titre que `Retract` :

```python
if st.name in ("Retract", "Present"):
    in_cell = False
```

Sans ça, un Ctrl-C pendant la présentation ferait repasser le bras par `Above`,
au-dessus du plateau, alors que la main est à un demi-mètre devant le torse.
C'est la seule ligne de la logique de sécurité qui bouge, et elle ne peut
s'exécuter que sur le chemin `--tendre`.

### Les données

`config/cases_plateau9.json` est remplacé par le `cases.json` courant de
PC-simu, et `mujoco/unitree_G1_D_plateau.xml` régénéré avec
`python3 mujoco/build_plateau9_scene.py`. Les deux dépôts doivent nommer les
objets pareil, sinon la vision parlera d'un `serum_phy` que le pont ne connaît
pas.

```
case 2  gaz                  -> libre_2                (abandonnee, cylindre de test)
case 4  pansement_compressif -> serum_phy
case 6  aiguille_decomp      -> gaz                    (la compresse)
case 7  pince_stylo          -> doliprane
```

Les hauteurs de bord n'ont pas été touchées : votre `build_plateau9_scene.py`
fixe déjà `wall_h = 0.011`, soit 22 mm, ce qui correspond au rebord abaissé que
nous avons validé côté simulation aujourd'hui.

## Ce qui a été vérifié

Tout l'étage planification, qui ne demande que `mujoco` et `numpy` :

- séquence par défaut identique au dépôt d'origine, cases 7 et 9, au milliardième ;
- `--tendre` planifie et passe `verify_trajectory_collision_free` à 20 ms sur
  les cases 7 et 9, les deux bras ;
- `--porter` planifie et passe le même contrôle, à droite et à gauche ;
- les deux postures respectent `ARM_JOINT_LIMITS_BRIDGE` ;
- cinq tests ajoutés dans `tests/test_g1d_pont_reel.py`, classe
  `TestPresentationEtPortage`, qui tournent sans DDS :

```
python3 -m unittest -v tests.test_g1d_pont_reel.TestPresentationEtPortage
Ran 5 tests ... OK
```

## Ce qui n'a PAS été vérifié

- **Les cinq tests qui demandent DDS n'ont pas été rejoués.** `cyclonedds` ne
  compile pas dans l'environnement de la fusion et `unitree-sdk2py` n'y est pas
  distribué. À relancer chez vous avant tout essai robot :
  `python3 -m unittest -v tests/test_g1d_pont_reel.py`.
- **Rien n'a tourné sur le robot physique**, ni sur la boucle MuJoCo DDS.
- **Le maintien sur `Present` n'a pas été mesuré en conditions réelles.** Trois
  secondes est un défaut prudent de simulation, pas une mesure de ce qu'il faut
  à une personne pour saisir un objet. Commencer à 8 ou 10.
- **La chute après `Handover` n'est pas rattrapée.** Si personne ne prend
  l'objet, il tombe. Il n'y a aucune détection de prise.

## État des cases, inchangé par la fusion

Avant comme après, seules les cases 7 et 9 passent la tolérance d'IK de 10 mm :

```
case 1 seringue       Lift    35.8 mm
case 2 libre_2        Above   12.2 mm, penetration 251 mm
case 3 gants          Above   42.3 mm, penetration 1112 mm
case 4 serum_phy      Lift    11.6 mm
case 5 pansement_th.  Above   10.2 mm
case 6 gaz            Above   15.6 mm
case 7 doliprane      OK
case 8 rouleau        Descend  1.7 mm mais 7.0 mm de penetration
case 9 ciseaux        OK
```

J'ai essayé d'ajouter des graines « bras tendu » au solveur pour débloquer les
cases proches de la tolérance : aucun gain, la case 5 passe de 10.2 à 10.1 mm et
rien d'autre ne bouge. Ce n'est donc pas un problème de graine. C'est la
géométrie des points d'approche, `p0 + [0, 0, 0.085]` avec un `fwd_grasp` fixe,
qui ne convient pas à ces cases. Le code de cette tentative n'est pas livré,
puisqu'il n'apporte rien.

## Fichiers modifiés

```
g1d_pont_reel.py                    options, etapes Present/Handover/Carry, dwell
mujoco/ik_grasp_planner.py          HANDOVER_POSTURES, CARRY_POSTURES, posture_bras_tendu
config/cases_plateau9.json          donnees PC-simu a jour
mujoco/unitree_G1_D_plateau.xml     regenere depuis le json
tests/test_g1d_pont_reel.py         classe TestPresentationEtPortage
GUIDE_TEST_ROBOT_REEL.txt           etapes 6 et 7
FUSION.md                           ce fichier
```

## À faire avant le premier essai robot

1. `python3 -m unittest -v tests/test_g1d_pont_reel.py` chez vous, avec DDS.
2. `--case 7 --tendre --jusqua Present` en **dry-run**, et lire la pose
   `Present` affichée.
3. Le même en `--envoyer`, E-STOP en main, personne devant le bras.
4. Seulement ensuite la séquence entière avec `--attente 10`.
5. `--porter right` en dry-run, puis en envoi, sans poche la première fois.

# Banc de préhension T.A.R.S.-Med — MuJoCo et robot

Banc de manipulation pour le hackathon Adopt IA, piste 2. Unitree G1 29 ddl,
deux mains Dex3-1, plateau à compartiments sanglé sur le torse, ceinture
porte-canettes dans le dos.

**État au 1er décembre 2026.** Deux objets saisis et levés de bout en bout, le
flacon et le garrot. Le même code pilote la simulation et le robot : seul
`config.py` change.

| objet | diamètre | résultat |
| --- | --- | --- |
| flacon | 36 mm | **OK**, levée 150 mm, 10/10 en campagne, tolérance 12 mm |
| garrot | 50 mm | **OK** nominal, levée 160 mm, mais 4/8 en campagne |
| bistouri | 15 mm | hors plage de la main, minimum 30 mm |
| gaze | 16 mm | hors plage de la main |
| canettes | 66 mm | taux de prise 0,14, hors bande utile de fermeture |

## Installation

Référence : Ubuntu 22.04, Python 3.10, MuJoCo 3.3.7. La version de MuJoCo
compte : la cinématique est identique d'une version à l'autre, mais la physique
de contact diverge de quelques degrés sur l'inclinaison de l'objet en main.
Pour comparer des chiffres entre machines, prenez la même.

### Depuis le dépôt, cas normal

Le dépôt ne contient pas les meshes du G1. Ils viennent de `mujoco_menagerie` et
sont référencés par un lien symbolique `assets` que chaque machine crée
elle-même. Ne pas lancer `bootstrap.py` dans ce cas : les XML sont déjà
versionnés et il refusera.

    git clone git@github.com:ESME-ADOPT-AI-HACKATHON/PC-simu.git
    cd PC-simu
    python3 -m venv .venv && source .venv/bin/activate
    pip install mujoco==3.3.7 numpy
    git clone https://github.com/google-deepmind/mujoco_menagerie.git ../mujoco_menagerie
    ln -s "$(cd ../mujoco_menagerie/unitree_g1/assets && pwd)" assets
    python3 build_scene.py
    python3 tars.py

### Depuis zéro, sans le dépôt

    pip install mujoco==3.3.7 numpy
    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    python3 bootstrap.py ../mujoco_menagerie/unitree_g1

`bootstrap.py` copie le modèle, greffe le plateau et la ceinture, pose les sites
de préhension dans les paumes et construit la scène. À lancer une seule fois.
Prendre `g1_with_hands.xml` et surtout pas `g1.xml`, dont les mains n'ont aucune
collision.

### Chemin robot, en plus

    pip install cyclonedds
    git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git
    cd unitree_sdk2_python && pip install -e . --no-deps --no-build-isolation

Les trois options ne sont pas cosmétiques. `-e` parce qu'en installation normale
pip ne copie pas `utils/lib/crc_amd64.so`, et le CRC est obligatoire sur
`rt/arm_sdk` : sans lui le premier envoi lève `OSError`. `--no-deps
--no-build-isolation` pour que pip ne recompile pas CycloneDDS depuis les
sources, ce qui réclame `CYCLONEDDS_HOME`. Sur la Jetson c'est
`crc_aarch64.so`.

Si vous réinstallez un jour : désinstaller laisse le dossier vide dans
`site-packages`, Python le voit alors comme paquet espace de noms, `__file__`
devient `None` et tout casse de façon illisible. Supprimer le dossier à la main.

## Lancer

### Simulation

    python3 tars.py                     les 7 objets, table, sans affichage
    python3 tars.py flacon --vue        un objet, avec le viewer
    python3 prendre.py                  les 7 cases par le point d'entrée réel
    python3 prendre.py 2 flacon --vue   une case, un objet
    python3 view.py                     juste la scène, sur la keyframe

### Mesure

    python3 diag_ik.py                  qualité des poses, 3 s, sans physique
    python3 campagne.py flacon -n 10 --mm 5    taux de réussite sous décalage
    python3 campagne.py flacon --balayage      limite de tolérance de placement
    python3 portee.py --approche dessus        où poser un compartiment
    python3 diag_doigts.py              distance doigt vers objet, phase par phase
    python3 carte.py                    carte de dégagement autour d'un objet

### Chemin robot

    python3 verif_dds.py                6 tests, aucun robot, domaine 1
    python3 robot_bouchon.py            faux robot, terminal 1
    python3 essai_robot.py flacon       trajectoire complète, terminal 2
    python3 mains.py                    autotest du pilote de main

Sur le robot : `config.PILOTE_CORPS = "arm_sdk"`, `config.PILOTE_MAIN =
"dex3_dds"`, puis `--domaine 0 --iface <carte en 192.168.123.x>`.

## Point d'entrée

    import prendre
    r = prendre.prendre(2, prendre.PRISES["flacon"])
    r["etat"]   # ok | case_inconnue | hors_plage_main | ik_inatteignable
                # | pas_de_contact | objet_perdu

`case` est un numéro de compartiment, pas un objet : la vision dit quel objet
est dans quelle case, le plateau dit où est la case. `prise` est la fiche de
l'objet, un enregistrement à sept champs. La pose est reconstruite depuis le
site du compartiment et jamais lue sur l'objet, parce que sur le robot la pose
vraie de l'objet n'existe pas. Écart mesuré avec la pose vraie : 0,036 mm.

Chaque étape sort une cause d'échec explicite, jamais un simple faux.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `config.py` | Toutes les cotes et tous les paramètres. Seul fichier à éditer. |
| `build_scene.py` | Génère la géométrie et recale la keyframe. |
| `ik.py` | Cinématique inverse, un solveur pour les deux bras. |
| `mains.py` | Interface main. Pilotes `dex3_mujoco` et `dex3_dds`. |
| `pilote_corps.py` | Pilote du haut du corps. `mujoco` et `arm_sdk`. |
| `tars.py` | Planification et exécution. Point d'entrée du banc. |
| `prendre.py` | `prendre(case, prise)`, point d'entrée de la machine à états. |
| `campagne.py` | Campagnes d'essais et tolérance au mauvais placement. |
| `portee.py` | Carte de portée, où poser un compartiment. |
| `diag_ik.py` | Qualité des poses sans physique. |
| `verif_dds.py` | Autotest du chemin DDS, sans robot. |
| `robot_bouchon.py` | Faux robot DDS pour répéter la chaîne complète. |
| `essai_robot.py` | Déroule une saisie par le chemin robot. |
| `bootstrap.py` | Installation initiale depuis mujoco_menagerie. |

`plateau.xml`, `ceinture.xml`, `objets.xml`, `canettes.xml` et `g1_tars.xml`
sont générés, ne pas les éditer à la main.

## Modifier

Géométrie du matériel, reconstruction obligatoire :

    # editer config.py : PLATEAU, CEINTURE, OBJETS, CANETTES
    python3 build_scene.py && python3 tars.py

Paramètres de prise, pas de reconstruction :

    # editer config.py : PRISE, DZG, MARGE, SERRAGE, APPROCHE, POCHE, TRAJ
    python3 tars.py flacon --vue

- `APPROCHE["objet"]` : `lateral` par défaut, `epaule`, ou `dessus`
- `SERRAGE["objet"]` : surplus de fermeture, pour amener un gros objet dans la
  bande utile
- `TRAJ["points"]` : échantillonnage des descentes, **12 est l'optimum**

## Règles de conception mesurées

Chiffres mesurés sur le modèle, pas estimés. Ils conditionnent la conception
des manches imprimés.

1. **La Dex3-1 ouvre de 86 à 30 mm.** Rien en dessous de 30 mm de diamètre.
2. **La bande utile de fermeture est 40 à 60 % de course.** C'est la contrainte
   qui commande tout le reste. Le flacon à 36 mm se prend à 40 %, le garrot à
   50 mm à 26 %, les canettes à 66 mm à 14 %. En dessous de la bande les doigts
   sont à peine fléchis, le point de contact est mauvais et la main pousse
   l'objet au lieu de l'enserrer. **Viser 36 à 45 mm de diamètre de préhension.**
3. **L'approche par le dessus bat largement la latérale en portée.** 313 cases
   atteignables contre 132. Enveloppe par le dessus : x de 0,10 à 0,30,
   \|y\| jusqu'à 0,24, z de 0,72 à 1,00. En latéral : \|y\| jusqu'à 0,16 et
   z ≥ 0,76 seulement.
4. **Ne pas remonter le plateau.** Par le dessus, la meilleure rangée unique
   tombe à z = 0,72, soit la hauteur actuelle, avec 7 compartiments par côté.
   La contrainte de hauteur ne valait que pour l'approche latérale.
5. **Une prise latérale dans un bac à rebord de 30 mm demande un objet d'au
   moins 110 mm de haut**, la main faisant 77 mm d'épaisseur. Ne s'applique pas
   à l'approche par le dessus, qui est donc la bonne pour un objet court.
6. **Tolérance de placement : 12 mm.** Le flacon tient 10/10 à 5 mm de décalage
   et 5/5 à 12 mm, rotation de 15 degrés comprise. Ça casse vers 20 mm. Un
   compartiment de 120 sur 200 mm tient ça sans effort.
7. **Le rebord de 30 mm cale l'objet pendant la fermeture.** À 16 mm le flacon
   bascule. Le compartiment fait donc une partie du travail de préhension.
8. **Une main par côté.** Atteindre un compartiment du côté opposé écrase
   l'épaule contre le tronc.
9. **Un objet d'élancement supérieur à 3 bascule au moindre frôlement.** Manches
   trapus.
10. **Échantillonner plus fin dégrade la prise.** 12 points donnent 15,2 degrés
    d'inclinaison et 6 contacts, 24 points donnent 18,0 degrés et 5 contacts, la
    descente étant deux fois plus lente. Plage utile 8 à 12, optimum 12.

## Pièges

- **Les segments verticaux doivent être échantillonnés en cartésien**, pas
  interpolés en angles, sinon une descente censée être verticale arrive en
  diagonale et percute l'objet.
- **Contraindre l'orientation complètement, mais pas sur les points de
  transit.** Le dégagement latéral n'a besoin que de son axe de doigts : y
  imposer l'orientation de prise complète sur-contraint le bras, qui s'y vrille
  puis se détord d'un coup. Cette seule correction a fait passer le flacon de
  106 mm à 1,0 mm d'erreur.
- **Résoudre les poses en chaîne**, chacune repartant de la précédente.
- **Mesurer avec `mj_geomDistance`**, pas avec les centres de geoms.
- **Le nombre de contacts est bruité.** 36 microns de décalage font basculer un
  contact. Juger sur la levée et l'inclinaison, qui sont stables.
- **`rt/lowcmd` fait tomber un robot debout** : il court-circuite le contrôleur
  d'équilibre et réclame le mode debug. Passer par `rt/arm_sdk`, qui cohabite
  avec le contrôleur par un poids de mélange écrit dans le champ q de
  l'articulation 29.
- **`arm_sdk` couvre les bras et la taille.** Toute articulation du canal
  absente des consignes doit recevoir sa position mesurée, jamais un zéro.
- **CycloneDDS se lie à une seule carte réseau.** Nommer explicitement celle
  qui porte 192.168.123.x.

## Reste à faire

1. Manches imprimés à 36-45 mm de diamètre, en priorité sur le garrot. C'est ce
   qui le fera passer de 4/8 à montrable.
2. Sur le robot, deux vérifications de trente secondes avant toute trajectoire :
   montée du poids `arm_sdk` bras en l'air, rien ne doit bouger ; et ordre des
   moteurs 5 et 6 de la main, index contre majeur, en commandant le moteur 3
   seul.
3. Canettes à 66 mm : hors de portée de cette main. Les remplacer ou les sortir
   du périmètre.
4. Lisser les segments encore interpolés en angles.

## Pince Dex1-1 et plateau à 9 cases, 2 décembre 2026

Les mains Dex3-1 sont remplacées par les pinces parallèles Dex1-1, et le
plateau à 4 compartiments par celui à 9 cases aux cotes relevées par le pôle
vision. Les objets du banc sont provisoirement neuf cylindres de test.

Après avoir recréé le lien `assets` vers mujoco_menagerie, copier les meshes
de la pince, qui ne peuvent pas vivre dans un lien symbolique :

    cp meshes_dex1/* assets/
    python3 build_scene.py

Meshes et bloc MJCF de la pince repris de `lerobot/unitree-g1-mujoco`
(`assets/g1_29dof_with_grippers.xml`), eux-mêmes issus d'`unitree_ros`.

### Ce qui est mesuré sur la pince, pas lu sur la fiche

- ouverture = 2q + 45,88 mm, de 0 à 94,9 mm, q de -0,023 à 0,0245 par mors
- contact sur un cylindre au TCP quand l'ouverture nominale égale le diamètre,
  à 0,4 mm près, vérifié de 15 à 80 mm
- mors de 29 mm d'épaisseur sur 66 mm, corps 69 x 58 x 62 mm
- 74 mm d'engagement avant que le corps n'arrive au niveau d'une cloison
- site de prise `{côté}_tcp` à 0,1615 m dans le repère `wrist_yaw`

Raideurs calibrées par essai de prise et levée : actionneurs kp = 40000, et
surtout contacts des mors en `solref="0.004 1"`. Avec les contacts par défaut
la pince enfonce les mors dans l'objet sans le tenir. `PRISE["serrage"]` passe
de 0,10 à 0,021, soit 2 mm : l'ancienne valeur venait de la main à doigts.

### Ajouter un objet à la place d'un cylindre

`cases.json`, régénéré par `build_scene.py`, donne par case son centre en
repère torse, le bras qui la dessert, l'angle des mors et **l'ouverture
maximale utilisable**. Un objet doit tenir dans cette ouverture, et dans le
petit côté de la case. Les trois patchs `patch_dex1.py`, `patch_banc.py` et
`patch_mains.py` sont la trace de la migration, ils ne se rejouent pas.

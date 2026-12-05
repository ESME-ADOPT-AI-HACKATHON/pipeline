# Déploiement 

Trois dépôts de notre organisation GitHub, ESME-ADOPT-AI-HACKATHON :

pipeline : la centrale (voix, vision, robot), le pont sim2real vers le G1-D, DEPLOIEMENT.md et banc/JOUR_J.md pour les pannes.
visual-recognition : le modèle YOLO du pôle vision.
thomas : les maillages du G1-D et les objets médicaux, qui servent à générer la scène.

Deux éléments viennent de l'extérieur, et la procédure les télécharge elle-même :

le modèle vosk vosk-model-small-en-us-0.15, sur alphacephei.com ;
le SDK Python Unitree, sur github.com/unitreerobotics/unitree_sdk2_python.


# T.A.R.S.-Med

Un Unitree G1-D tend à un soignant l'objet médical qu'on lui demande. On parle au micro, la caméra trouve l'objet sur le plateau, le bras va le chercher, le lève et le tend devant lui. Sans objet demandé, il peut aussi lever le bras droit à l'horizontale pour qu'on y accroche une poche de perfusion.

Projet de l'équipe ESME pour le hackathon Adopt IA, piste 2, manipulation.

Ce dépôt regroupe le banc de préhension en simulation, la centrale qui relie la voix, la vision et le bras, et le pont vers le vrai robot.

## La chaîne

```
micro --> vosk, pôle voix --> centrale.py --> vision YOLO, pôle vision
                                   |
                                   v
                 homographie : pixels -> mètres du plateau
                                   |
                                   v
           jumeau : l'objet de la scène va à la pose vue
                                   |
                                   v
     saisie dans les limites de la case --> levée --> présentation
```

La phrase doit commencer par l'activation du pôle voix, `give me`, suivie de l'objet : `give me the scissors`, `give me the syringe`, `give me the saline solution`. `infusion` lève le bras pour la perfusion, `error` annule.

## Démarrer

L'installation depuis une machine vide est dans [DEMO.md](DEMO.md) : dépôts à cloner, environnement Python, modèle vosk, construction de la scène. Une fois installé, deux terminaux sur l'écran de la machine, parce que le viewer MuJoCo et la fenêtre caméra ont besoin d'un affichage.

Terminal 1, la fenêtre de contrôle, qui montre les objets reconnus, la case qui en sort et la pince telle que le bras l'orientera :

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
python3 vue_debug.py --vision ~/visual-recognition --source 2
```

Terminal 2, la chaîne complète :

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
SCENE=scene_medicale.xml python3 centrale.py --micro \
    --modele-voix ~/vosk-model-small-en-us-0.15 \
    --vision ~/visual-recognition --source 2 --vue
```

`--clavier` à la place de `--micro ...` pour taper les phrases. `--centre-case` pour revenir à l'ancienne saisie au centre de la case. `--vitesse 8` si le geste paraît lent, ça n'accélère que l'affichage.

La calibration se fait dans la fenêtre de contrôle, touche `c`, en cliquant les quatre coins de la planche. La centrale relit le réglage quand il change.

## Organisation

```
DEMO.md                 installation et procédure de démonstration
banc/
  centrale.py           voix + vision + bras, le point d'entrée de la démo
  jumeau.py             l'objet de la scène va à la pose vue, puis la saisie
  mors.py               la règle d'angle et de visée, sans MuJoCo
  plan_image.py         homographie pixels -> mètres du plateau
  vue_debug.py          fenêtre de contrôle et calibration
  api.py                point d'entrée du banc : saisir_case, porter
  tars.py               cinématique, planification de prise, exécution
  prendre.py            une saisie, de l'approche à la levée
  fenetres_mors.py      mesure des angles de mors que chaque case laisse passer
  zones_visee.py        mesure de la zone où la pince peut viser dans chaque case
  campagne_jumeau.py    comparaison des règles de saisie sur des poses tirées au hasard
  client_perception.py  la perception sur une autre machine que la simulation
sim2real/               le pont DDS vers le G1-D, détaillé dans sim2real/FUSION.md
```

Le pôle voix n'a pas besoin de lire ce code : il appelle `centrale.traiter("give me the scissors")` et reçoit le résultat du geste.

## Comment le bras décide où et comment saisir

La vision rend le centre de l'objet en pixels et son axe long. L'homographie les convertit en position et en axe sur le plateau, et sur toute la chaîne l'erreur reste sous le centième de millimètre, pliage à 180 degrés compris.

Viser un objet réel n'a de sens en simulation que si l'objet simulé y est aussi, sinon la pince se referme sur le vide. Le jumeau déplace donc l'objet de la scène à la pose vue, en modifiant la keyframe d'où chaque geste repart, puis la restaure. Quand la pose vue ferait traverser une paroi, il rentre l'objet dans sa case et le dit, parce que la planche réelle n'a pas la disposition du plateau simulé.

Ensuite il faut choisir le point visé et l'angle des mors, et c'est là que les mesures ont changé le plan. La première version visait le centre de l'objet, mors perpendiculaires à son axe. Sur 43 poses perturbées de 10 mm et 20 degrés au plus, elle tenait l'objet dans 79 % des cas, alors que l'ancienne visée au centre de la case en tenait 91 %. La raison est mesurée et confirmée en vidéo : sur la seringue, la pré-ouverture ne laisse qu'un millimètre environ de chaque côté du corps, donc décaler la visée de 2 mm en travers pose un mors sur l'objet. En long, elle tolère 25 mm.

La règle actuelle suit donc l'objet seulement dans la marge que sa case laisse à la pince, mesurée une fois par objet :

| objet | angles de mors | visée en travers | visée en long |
| --- | --- | --- | --- |
| seringue | -5 à +10 | ±1 mm | ±25 mm |
| pansement thoracique | +70 à +90 | -5 à +6 mm | ±25 mm |
| ciseaux | +52,8 à +72,8 | -4 à +6 mm | ±5 mm |
| doliprane | angle de la case | ±6 mm | -25 à +20 mm |
| sérum physiologique | angle de la case | ±6 mm | ±20 mm |

L'angle visé est perpendiculaire à l'axe de l'objet, puis ramené dans sa fenêtre. Le point visé suit l'objet, puis est ramené dans sa zone. La même règle vit dans `mors.py` et sert aussi à la fenêtre de contrôle, comme ça la pince dessinée est celle que le bras utilise.

Ces valeurs ont été mesurées sur une copie de la scène. À refaire sur la vôtre, une dizaine de minutes :

```
SCENE=scene_medicale.xml python3 fenetres_mors.py
SCENE=scene_medicale.xml python3 zones_visee.py
SCENE=scene_medicale.xml python3 campagne_jumeau.py
```

## État au 3 décembre

Validé en simulation : la voix reconnaît les commandes du pôle voix, la caméra reconnaît les objets et leur orientation, le bras saisit, lève et tend l'objet, et lève le bras pour la perfusion. La saisie au centre de la case tient l'objet dans 91 % des poses perturbées.

Validé sur le vrai robot, par le pont sim2real : cases 7 et 9 saisies et tendues, en dry-run puis en envoi réel.

Ce qui n'est pas encore établi :

- la campagne avec les zones de visée n'a pas été lancée, donc la nouvelle règle n'est pas encore comparée chiffres à l'appui à la saisie au centre de la case ;
- la compresse échoue à son angle nominal sur la copie de la scène où les fenêtres ont été mesurées, elle y est donc figée à cet angle, alors qu'elle était tenue sur le banc l'après-midi ;
- le rouleau n'a pas de zone mesurée et garde la visée nominale ;
- le doliprane et le sérum sont modélisés en carré et en disque vus de dessus, donc leur orientation vue ne change rien en simulation ;
- doliprane et rouleau ne sont pas dans le vocabulaire du pôle voix ;
- la vision ne sert qu'en simulation, le pont réel ne la reçoit pas encore.

## Reste à faire

### Rendre le robot indépendant des cases

Aujourd'hui la perception n'a plus besoin des cases, mais le geste si. Compter 7 à 8 heures pour lever ça dans le plateau, ou 2 à 3 heures avec une surface plane sans rebords.

- Approche : remplacer la posture au-dessus de la case par une posture calculée au-dessus du point vu.
- Fenêtres et zones : les calculer depuis les parois autour de la pose vue au lieu de les mesurer une fois par objet dans sa case. C'est le point risqué ; les valeurs mesurées ci-dessus serviront de vérité terrain pour valider le calcul.
- Pré-ouverture : la régler sur la place libre autour de l'objet et non plus sur la case.
- Jumeau : autoriser un objet à changer de case.
- Table objet vers case : retirer `config.CASES` du chemin normal, ne la garder qu'en repli quand la caméra ne voit rien.
- Mesures : campagnes avec des objets posés n'importe où, pas seulement décalés dans leur case.

Tant que le robot travaille dans le plateau médical, les rebords restent une contrainte physique : le logiciel peut ignorer les cases, la pince doit toujours tenir compte des parois.

### Passer au robot réel avec la vision

Planifier avec le banc, exécuter avec le pont sim2real.

- Le banc a un pilote du robot, `CorpsArmSdk` sur `rt/arm_sdk`, jamais testé sur le robot, et le pilote de la vraie pince `Dex1Dds` n'est pas écrit. Le pont sim2real, lui, a fermé la pince sur de vrais ciseaux par `rt/lowcmd`, moteurs 31 et 33, avec sa couche de sécurité.
- Écrire dans `pilote_corps.py` un pilote qui envoie les trajectoires du banc à travers le `G1DRealBridge` de sim2real : 250 Hz, butées, vitesses limitées, dry-run par défaut, retour de sécurité.
- Fixer la caméra qui voit le plateau sur le robot, RealSense du torse ou tête, et régler l'homographie une seule fois, puisque le plateau est fixé aux hanches.
- Sauter l'étape du jumeau sur le robot, l'objet y étant réellement, et garder les fenêtres et les zones.
- Valider toute la chaîne sans robot avec le test en boucle de sim2real, où un MuJoCo joue le robot sur DDS, puis sur le robot : dry-run, arrêt à mi-geste, geste complet sous E-STOP.

Une caméra à 50 cm en 640 × 480 donne quelques millimètres sur le centre d'une boîte YOLO, alors que la seringue ne laisse qu'un millimètre en travers. Sur le robot, les zones de visée empêchent donc le bruit de la caméra de poser un mors sur l'objet.

### Le reste

- Indiquer dans DEMO.md où récupérer le dépôt du pôle modélisation, nécessaire à `setup.sh`.
- Mesurer la zone du rouleau et remesurer fenêtres et zones sur la scène de l'équipe.
- Pousser la branche `fusion-pipeline` sur le dépôt sim2real d'origine : le commit est prêt sur la machine de limace, il faut un compte qui a les droits.
- Demander au pôle modélisation un doliprane rectangulaire et une barrette de sérum, pour que leur orientation compte en simulation.
- Demander au pôle voix d'ajouter doliprane et rouleau à son jeu d'enregistrements, et de fournir son `transcriptions.json`, que la centrale lit tel quel.

## Sauvegarde

La version d'avant le jumeau, saisie au centre de la case, est taguée `centre-case-v1`. Pour la retrouver :

```
git checkout centre-case-v1 -- banc/
```

Le même comportement reste disponible sans changer de version, avec `--centre-case`.

# T.A.R.S.-Med

Un Unitree G1-D tend à un soignant l'objet médical qu'on lui demande. On parle au micro, la caméra trouve l'objet sur le plateau, le bras va le chercher, le lève et le tend devant lui. Sans objet demandé, il peut aussi lever le bras droit à l'horizontale pour qu'on y accroche une poche de perfusion.

Projet de l'équipe ESME pour le hackathon Adopt IA, piste 2, manipulation.

Ce dépôt regroupe le banc de préhension en simulation, la centrale qui relie la voix, la vision et le bras, et le pont vers le vrai robot.

## Déploiement

Trois dépôts de l'organisation ESME-ADOPT-AI-HACKATHON :

- `pipeline`, ce dépôt : la centrale, le banc de simulation et le pont sim2real vers le G1-D ;
- `visual-recognition` : le modèle YOLO du pôle vision ;
- `thomas` : les maillages du G1-D et les objets médicaux, qui servent à générer la scène.

Deux éléments viennent de l'extérieur et la procédure les télécharge elle-même : le modèle vosk `vosk-model-small-en-us-0.15` sur alphacephei.com, et le SDK Python Unitree sur github.com/unitreerobotics/unitree_sdk2_python.

Les procédures :

- [DEPLOIEMENT.md](DEPLOIEMENT.md) : un nouveau PC et un G1-D, de l'installation à la démo à la voix sur le vrai robot, avec les vérifications caméra, micro, réseau et calibration ;
- [DEMO.md](DEMO.md) : la démonstration en simulation ;
- [banc/JOUR_J.md](banc/JOUR_J.md) : les pannes déjà rencontrées devant le robot et leur remède.

## La chaîne

```
micro --> vosk, pôle voix --> centrale.py --> vision YOLO, pôle vision
                                   |
                                   v
                 homographie : pixels -> mètres du plateau
                                   |
                 +-----------------+-----------------+
                 v                                   v
     simulation : le jumeau pose            robot réel : la position vue
     l'objet de la scène à la pose          donne un numéro de case, le pont
     vue, saisie dans les limites           sim2real joue le geste prévu
     de la case, levée, présentation        pour cette case
```

La phrase doit commencer par l'activation du pôle voix, `give me`, suivie de l'objet : `give me the scissors`, `give me the syringe`, `give me the saline solution`. `infusion` lève le bras pour la perfusion, `error` annule.

## Démarrer

L'installation depuis une machine vide est dans [DEMO.md](DEMO.md) pour la simulation et dans [DEPLOIEMENT.md](DEPLOIEMENT.md) pour le robot. Une fois installé, deux terminaux sur l'écran de la machine, parce que le viewer MuJoCo et la fenêtre caméra ont besoin d'un affichage.

Terminal 1, la fenêtre de contrôle, qui montre les objets reconnus, la case qui en sort et la pince telle que le bras l'orientera :

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
python3 vue_debug.py --vision ~/visual-recognition --source 2
```

Terminal 2, la chaîne complète en simulation :

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
SCENE=scene_medicale.xml python3 centrale.py --micro \
    --modele-voix ~/vosk-model-small-en-us-0.15 \
    --vision ~/visual-recognition --source 2 --vue
```

Sur le vrai robot, on remplace `--vue` par `--robot --envoyer`. Sans `--envoyer`, le pont fait un dry-run et ne publie rien. Avec, il demande Entrée avant chaque geste.

`--clavier` à la place de `--micro ...` pour taper les phrases. `--centre-case` pour revenir à l'ancienne saisie au centre de la case. `--vitesse 8` si le geste paraît lent, ça n'accélère que l'affichage. `--jusqua Present` arrête le geste réel bras tendu, sans lâcher l'objet.

La calibration se fait dans la fenêtre de contrôle, touche `c`, en cliquant les quatre coins de la planche. La centrale relit le réglage quand il change.

## Organisation

```
DEPLOIEMENT.md          nouveau PC et G1-D, jusqu'à la démo sur le robot
DEMO.md                 installation et démonstration en simulation
banc/
  centrale.py           voix + vision + bras, le point d'entrée de la démo
  verif_jour_j.py       contrôle avant robot : pont, réseau, caméra, micro, dry-run
  JOUR_J.md             procédure du créneau robot et pannes connues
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

## Ce que fait le pont sur le vrai robot

Le pont ne reçoit de la centrale qu'un numéro de case. Il cherche dans sa propre scène l'objet modélisé dans cette case et planifie depuis la pose mesurée du robot : posture d'approche fixe par bras, IK, contrôle de collision à 2 mm de pénétration, puis publication sur `rt/lowcmd`, moteurs 15 à 28 pour les bras, 31 et 33 pour les pinces.

Trois conséquences, vues sur le robot le 4 décembre :

- le bras va là où le modèle place la case, quelle que soit la position de la caméra. Le plateau réel doit donc être calé sur le modèle : centre 20 cm devant le repère du torse et 13 cm dessous, case 9 à 28,7 cm devant et 12,5 cm à gauche, case 7 à 29,8 cm devant et 10,9 cm à droite. La procédure de calage est dans [DEPLOIEMENT.md](DEPLOIEMENT.md) ;
- chaque objet y est un cylindre debout de 6 cm de diamètre et 9 cm de haut, saisi à mi-hauteur, avec une fermeture calculée sur ce diamètre. Un objet couché passe sous les mors, ce qui explique les ciseaux manqués à plat ;
- seules les cases 7 et 9 passent l'IK du pont. La case 4 sort à 11,6 mm pour une tolérance de 10 mm, et la centrale refuse les autres cases sans rien envoyer.

## État au 4 décembre

Validé en simulation : la voix reconnaît les commandes du pôle voix, la caméra reconnaît les objets et leur orientation, le bras saisit, lève et tend l'objet, et lève le bras pour la perfusion. La saisie au centre de la case tient l'objet dans 91 % des poses perturbées.

Validé sur le vrai robot : la chaîne complète tourne depuis un PC relié au G1-D en RJ45, avec le micro et une webcam USB fixée sur le robot. On dit `give me ...`, la webcam trouve l'objet, la calibration donne sa case et le pont fait le geste sur les cases 7 et 9, en dry-run puis en envoi réel, au clavier puis à la voix.

Ce qui n'est pas encore établi :

- sur le robot, la trajectoire dépend encore de la case : la position vue par la caméra ne sert qu'à choisir le numéro de case ;
- la campagne avec les zones de visée n'a pas été lancée, donc la nouvelle règle n'est pas encore comparée chiffres à l'appui à la saisie au centre de la case ;
- la compresse échoue à son angle nominal sur la copie de la scène où les fenêtres ont été mesurées, elle y est donc figée à cet angle, alors qu'elle était tenue sur le banc l'après-midi ;
- le rouleau n'a pas de zone mesurée et garde la visée nominale ;
- le doliprane et le sérum sont modélisés en carré et en disque vus de dessus, donc leur orientation vue ne change rien en simulation ;
- doliprane et rouleau ne sont pas dans le vocabulaire du pôle voix.

## Reste à faire

### Détacher les trajectoires du robot réel des cases

C'est la suite prioritaire. La perception sait déjà où est l'objet. Sur le robot, il faut que le geste vise cette position au lieu du modèle de la case.

- Cible : ajouter au pont une option du type `--cible x,y,angle` en mètres du plateau, remplie par la centrale depuis l'homographie, à la place de `--case N` qui va chercher l'objet modélisé dans la scène.
- Hauteur et fermeture : les régler sur l'objet au lieu du cylindre de 60 × 90 mm. `banc/geometries.json` donne déjà sa longueur et sa largeur, il faut y ajouter la hauteur. Ça règle les objets fins ou couchés comme les ciseaux.
- Angle des mors : appliquer la règle de `mors.py`, aujourd'hui l'angle est fixé par case dans `sim2real/config/cases_plateau9.json`.
- Portée : les postures d'approche du pont sont fixes par bras et l'IK échoue hors des cases 7 et 9. Il faut des approches calculées au-dessus du point visé pour couvrir le reste du plateau.
- Sécurité : garder le seuil de collision à 2 mm, le dry-run par défaut et l'arrêt à mi-geste avec `--jusqua` pour chaque nouvel essai.

L'autre voie reste ouverte : planifier avec le banc, qui sait déjà viser la pose vue, et exécuter avec le pont. Le banc a un pilote `CorpsArmSdk` sur `rt/arm_sdk` jamais testé sur le robot, et le pilote de la vraie pince `Dex1Dds` n'est pas écrit. Il faudrait écrire dans `pilote_corps.py` un pilote qui envoie les trajectoires du banc à travers le `G1DRealBridge` de sim2real, à 250 Hz, avec butées, vitesses limitées, dry-run par défaut et retour de sécurité. On sauterait alors le jumeau sur le robot, puisque l'objet y est réellement, en gardant les fenêtres et les zones.

Une caméra à 50 cm en 640 × 480 donne quelques millimètres sur le centre d'une boîte YOLO, alors que la seringue ne laisse qu'un millimètre en travers. Sur le robot, les zones de visée empêchent donc le bruit de la caméra de poser un mors sur l'objet.

### Détacher le banc de simulation des cases

Aujourd'hui la perception n'a plus besoin des cases, mais le geste du banc si. Compter 7 à 8 heures pour lever ça dans le plateau, ou 2 à 3 heures avec une surface plane sans rebords.

- Approche : remplacer la posture au-dessus de la case par une posture calculée au-dessus du point vu.
- Fenêtres et zones : les calculer depuis les parois autour de la pose vue au lieu de les mesurer une fois par objet dans sa case. C'est le point risqué ; les valeurs mesurées plus haut serviront de vérité terrain pour valider le calcul.
- Pré-ouverture : la régler sur la place libre autour de l'objet et non plus sur la case.
- Jumeau : autoriser un objet à changer de case.
- Table objet vers case : retirer `config.CASES` du chemin normal, ne la garder qu'en repli quand la caméra ne voit rien.
- Mesures : campagnes avec des objets posés n'importe où, pas seulement décalés dans leur case.

Tant que le robot travaille dans le plateau médical, les rebords restent une contrainte physique : le logiciel peut ignorer les cases, la pince doit toujours tenir compte des parois.

### Le reste

- Indiquer dans DEMO.md où récupérer le dépôt du pôle modélisation, nécessaire à `setup.sh` ; DEPLOIEMENT.md le clone déjà.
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

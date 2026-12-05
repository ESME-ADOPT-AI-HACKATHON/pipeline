# Déployer T.A.R.S.-Med sur un nouveau PC et un autre G1-D

La chaîne : on parle au micro, la webcam repère l'objet et sa case sur le plateau, la centrale lance le pont sim2real et le bras du G1-D prend l'objet et le tend. Validé le 4 décembre 2026 sur un G1-D à pinces Dex1, piloté depuis un PC Fedora relié au robot en RJ45.

## 0. Matériel

- PC Linux avec écran, port RJ45 et Python 3.10. Tout se lance dans un terminal local, parce que la calibration ouvre des fenêtres.
- Webcam USB fixée solidement, qui voit les quatre coins du plateau.
- Micro, celui du PC suffit.
- G1-D avec pinces Dex1, plateau 9 cases fixé devant le torse, télécommande, arrêt d'urgence.

## 1. Dépôts et modèle voix

```
cd ~
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/pipeline
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/thomas ~/thomas_src/thomas-main
curl -L -O https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && unzip -q vosk-model-small-en-us-0.15.zip
mkdir -p ~/tars_med_ws && ln -s ~/pipeline/sim2real ~/tars_med_ws/tars_med_g1d_sim2real
```

Le modèle vosk se prend chez alphacephei, vu que dans le dépôt du pôle voix il est stocké en Git LFS et un téléchargement ZIP ne rend que des pointeurs. Le lien symbolique permet aux scripts de trouver le pont à son chemin par défaut.

## 2. Environnements Python

Il en faut deux, parce que `cyclonedds` 0.10.2 et le SDK Unitree imposent leurs versions au pont.

Le pont :

```
cd ~/pipeline/sim2real
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python ~/unitree_sdk2_python
.venv/bin/pip install -e ~/unitree_sdk2_python --no-deps --no-build-isolation
.venv/bin/python -c "import cyclonedds, unitree_sdk2py, mujoco; print('pont OK', mujoco.__version__)"
```

Le SDK s'installe en `-e` car une installation normale ne copie pas la bibliothèque du CRC, et le premier envoi au robot échoue.

La vision, la voix et la centrale :

```
cd ~/visual-recognition
python3.10 -m venv .venv-vision
.venv-vision/bin/pip install -r requirements.txt
.venv-vision/bin/pip install mujoco numpy vosk sounddevice rapidfuzz metaphone
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate && bash setup.sh
```

`setup.sh` doit finir sur `Banc monte`. Toutes les commandes suivantes se lancent depuis `~/pipeline/banc` avec ce venv activé.

## 3. Réseau robot

```
ip -br a
sudo nmcli con add type ethernet ifname enp2s0 con-name g1 ipv4.method manual ipv4.addresses 192.168.123.99/24
sudo nmcli con up g1
ping -c 3 192.168.123.161
```

`ip -br a` donne le nom de la carte RJ45. Si ce n'est pas `enp2s0`, remplacez-le ici et passez `--interface <nom>` aux commandes de la suite. Le ping doit répondre une fois le robot allumé et branché.

## 4. Vérifications sans robot

Caméra :

```
python3 vue_debug.py --vision ~/visual-recognition --source 2
```

L'image doit montrer le plateau avec les objets étiquetés. Si elle est noire ou montre la webcam intégrée, essayez `--source 0`, puis 1 et 3. Quittez avec `q`.

Micro :

```
python3 centrale.py --test-micro 5
```

Parlez pendant les cinq secondes, le niveau affiché doit monter. S'il reste nul, `wpctl status`, puis `wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0`.

Contrôle global, qui doit finir avec zéro ECHEC :

```
python3 verif_jour_j.py --source 2
```

Chaîne complète à blanc. Tapez `scissors`, la sortie doit finir sur `rt/lowstate silent` puisque le robot n'est pas branché :

```
SCENE=scene_medicale.xml python3 centrale.py --robot --clavier --vision ~/visual-recognition --source 2
```

## 5. Robot branché

Mettez le robot dans le mode où son contrôleur interne lâche les bras. Sinon il se bat avec nos commandes et le robot tremble. Placez les bras le long du corps, coudes pliés à 90°, poignets droits. Avec une pose de départ tordue, le pont refuse le geste (`Path collision during stage 'Clear'`), donc on replace les bras et on recommence.

```
python3 verif_jour_j.py --robot --sans-micro
```

Ce test fait un dry-run réel sur la case 9 : le robot répond, le plan part de sa vraie pose et rien n'est envoyé. On continue seulement quand cette ligne est OK.

## 6. Caler le plateau sur le bras

Le pont vise des positions fixes, mesurées dans le repère du torse :

| | devant | côté | hauteur |
| --- | --- | --- | --- |
| centre du plateau | 20 cm | centré | 13 cm sous le repère |
| case 9, bras gauche | 28,7 cm | 12,5 cm à gauche | |
| case 7, bras droit | 29,8 cm | 10,9 cm à droite | |

Sur un autre robot ou avec un autre plateau, on cale le plateau physique sur ces positions. On arrête le bras pince ouverte au-dessus de la case. Lancez d'abord sans `--envoyer` pour le dry-run, puis avec, l'arrêt d'urgence en main :

```
cd ~/pipeline/sim2real && .venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 --case 9 --tendre --jusqua Above --envoyer
```

Faites glisser le plateau jusqu'à ce que l'objet soit centré entre les mors, puis fixez-le. Recommencez avec `--case 7` pour vérifier l'autre bras.

## 7. Calibrer la caméra

À refaire chaque fois que la caméra ou le plateau bouge.

```
python3 vue_debug.py --vision ~/visual-recognition --source 2
```

Touche `c`, puis quatre clics dans l'ordre avant-gauche, avant-droit, arrière-droit, arrière-gauche. L'avant est le bord le plus loin du torse, la gauche est celle du robot. Cliquez les quatre coins sur le même repère, tous sur le bord intérieur ou tous sur le cadre. Vérifiez que la grille tombe sur les cases et que l'objet de la case 9 s'affiche `case 9`. Quittez avec `q` pour libérer la webcam.

## 8. Démonstration

Premier essai au clavier, arrêté bras tendu sans lâcher l'objet :

```
SCENE=scene_medicale.xml python3 centrale.py --robot --envoyer --jusqua Present --clavier --vision ~/visual-recognition --source 2
```

Puis à la voix :

```
SCENE=scene_medicale.xml python3 centrale.py --robot --envoyer --micro --modele-voix ~/vosk-model-small-en-us-0.15 --vision ~/visual-recognition --source 2
```

Dites `give me the scissors` et appuyez sur Entrée quand le pont le demande. La pince s'ouvre 8 secondes après la présentation, donc quelqu'un doit être prêt à prendre l'objet. `infusion` lève le bras droit.

## Limites connues

- Seules les cases 7 et 9 passent. Sur les autres, le solveur IK du pont sort de sa tolérance, et la centrale refuse la case sans rien envoyer.
- Le pont modélise chaque objet comme un cylindre debout de 6 cm de diamètre et 9 cm de haut, et il saisit à mi-hauteur. Il lui faut donc un objet debout, haut d'au moins 6 cm et large de 2 à 8 cm dans le sens gauche-droite du robot. Un objet posé à plat passe sous les mors.
- Le seuil de collision du pont est de 2 mm. On ne le relève jamais, on corrige la pose de départ.
- Les pannes déjà rencontrées et leurs remèdes sont dans `banc/JOUR_J.md`.

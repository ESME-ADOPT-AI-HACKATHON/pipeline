# T.A.R.S.-Med — faire tourner la démonstration

Micro, caméra, bras simulé. On parle, la caméra reconnaît l'objet et sa
case, le bras va le chercher et le tend.

Ce document part d'une machine vide. Comptez vingt minutes la première
fois, deux minutes les suivantes.

## Ce qu'il faut sur la machine

Une webcam qui voit la planche, un micro, et un écran : le viewer MuJoCo
et la fenêtre caméra ont besoin d'un affichage, donc tout se lance dans un
terminal **local**, pas en SSH. Une carte NVIDIA est un confort, pas une
obligation.

## Installation

Les quatre dépôts. Le pôle vision et le pôle voix gardent les leurs, on ne
les recopie pas ici pour ne pas diverger de leur travail.

```
cd ~
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/pipeline
git clone https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition
```

Le dépôt du pôle modélisation (thomas) fournit les maillages du G1-D et le
script qui pose les objets médicaux. La scène n'est pas suivie dans git,
elle se régénère, donc ce dépôt est nécessaire :

```
cd ~ && rm -rf thomas_src && mkdir thomas_src && unzip -q thomas-main.zip -d thomas_src
```

Un seul environnement Python fait tourner la vision et le banc. **Python
3.10 ou 3.12**, pas 3.14 : ni `torch` ni `numpy` n'ont de binaire pour
3.14 et pip tenterait de les compiler.

```
cd ~/visual-recognition
python3.12 -m venv .venv-vision
.venv-vision/bin/pip install -r requirements.txt
.venv-vision/bin/pip install mujoco numpy vosk sounddevice rapidfuzz metaphone
```

Le modèle vosk **ne se prend pas dans le dépôt du pôle voix** : il y est
stocké en Git LFS, et un téléchargement ZIP de GitHub ne rend que des
fichiers de 133 octets qui ne sont pas le modèle. À prendre à la source :

```
cd ~ && curl -L -O https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip -q vosk-model-small-en-us-0.15.zip
```

Le petit modèle suffit largement : le vocabulaire fait cinq mots.

Enfin la scène :

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate && bash setup.sh
```

Il doit finir par `Banc monte`.

## Lancer la démonstration

Deux terminaux, tous les deux sur l'écran de la machine.

**Terminal 1, la fenêtre de contrôle.** Montre ce que la caméra voit, les
objets reconnus, et la case qui en sort.

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
python3 vue_debug.py --vision ~/visual-recognition --source 2
```

`--source` est le numéro de la caméra. Les numéros bougent d'un branchement
à l'autre : si l'image est noire ou montre la webcam intégrée, essayez 0,
1, 2, 3.

**Terminal 2, la chaîne complète.**

```
cd ~/pipeline/banc && source ~/visual-recognition/.venv-vision/bin/activate
SCENE=scene_medicale.xml python3 centrale.py --micro \
    --modele-voix ~/vosk-model-small-en-us-0.15 \
    --vision ~/visual-recognition --source 2 --vue
```

Dites, en anglais : `give me the syringe`, `give me the scissors`,
`give me the saline solution`, `infusion`. `error` annule.

Le mot d'activation `give me` est exigé au micro, pour qu'une conversation
autour du robot ne déclenche pas un geste. Il est retenu huit secondes,
parce que vosk coupe souvent la phrase en deux.

## Calibrer

À refaire dès que la caméra ou la planche bouge.

Dans la fenêtre de contrôle, touche `c`. L'image se fige, cliquez les
quatre coins de la planche dans l'ordre affiché : avant-gauche,
avant-droit, arrière-droit, arrière-gauche. Entrée valide, la grille se
redessine aussitôt.

Les quatre coins au même repère, tous sur la zone colorée ou tous sur le
cadre. Mélanger les deux décale tout.

La grille ne se superposera pas à vos cases réelles, et ce n'est pas le
but : le plateau simulé a sa propre disposition. Ce qui compte est que les
quatre coins de la grille tombent sur les quatre coins de la planche, et
que la flèche rouge pointe vers le bord qui joue l'avant.

La centrale relit le réglage quand il change : pas besoin de la relancer.

## Quand ça ne marche pas

**Un mot n'est pas reconnu.** Notez ce que vosk a écrit, c'est affiché, et
ajoutez-le dans `banc/variantes.json`, puis relancez le terminal 2 :

```json
{"serum_phy": ["selling saudi shirt"], "ciseaux": ["the series"],
 "seringue": ["sewage"]}
```

C'est la méthode du pôle voix : on note ce que la reconnaissance rend
vraiment plutôt que d'espérer qu'elle tombe juste. Si vous récupérez leur
`transcriptions.json`, posez-le dans `banc/`, il est lu tel quel avec
leurs étiquettes.

**Le micro n'entend rien.** D'abord vérifier le micro seul :

```
python3 centrale.py --test-micro 3
```

Il annonce un niveau et un verdict. S'il dit silence, l'entrée est coupée
au niveau système, ou c'est le mauvais périphérique : `--peripherique` et
un morceau du nom, par exemple `--peripherique alc`. Ne donnez pas un
numéro, ils changent quand on branche une caméra.

**La case annoncée est fausse.** Regardez la fenêtre de contrôle. Si
l'étiquette donne le mauvais nom d'objet, c'est la reconnaissance qui se
trompe, approchez la caméra ou améliorez l'éclairage. Si le nom est bon
mais la case fausse, c'est la calibration : touche `c`.

**Le geste est trop lent.** `--vitesse 8`. Cela n'accélère que
l'affichage, pas la physique ni la prise.

**Tester sans parler.** Remplacez `--micro --modele-voix ...` par
`--clavier`. L'activation n'est alors pas exigée, `syringe` suffit.

**Tester sans caméra.** Enlevez `--vision` et `--source`. Le bras saisit
au centre de la case nominale.

## Comment c'est organisé

```
banc/        le banc MuJoCo et la pipeline
  tars.py        cinématique, planification de prise, exécution
  prendre.py     une saisie, de l'approche à la levée
  api.py         le point d'entrée du banc : saisir_case, porter
  centrale.py    micro + vision + bras. Le point d'entrée de la démo
  plan_image.py  pixels de la caméra -> mètres du plateau
  vue_debug.py   la fenêtre de contrôle, et la calibration
sim2real/    le pont vers le vrai robot, DDS, pour quand il revient
```

Le pôle voix n'a pas besoin de lire ce code : il appelle
`centrale.traiter("give me the scissors")` et reçoit le résultat du geste.

## Ce qui reste ouvert

Le bras vise le **centre de la case**, pas la coordonnée exacte vue par la
caméra. `--coordonnee` fait l'inverse, mais l'objet de la scène restant au
centre de sa case, la pince se referme alors à côté de lui. Pour que la
visée exacte ait un sens, il faudrait déplacer l'objet simulé là où la
caméra voit le vrai. Le crochet existe, `apres_reset` dans `prendre()`.

Deux objets du plateau, le doliprane et le rouleau, ne sont pas dans le
vocabulaire du pôle voix et ne sont donc pas demandables à la voix.

Sur le pont réel, seules les cases 7 et 9 passent la tolérance d'IK de
10 mm. Les autres échouent de 1 à 26 mm, sans collision : c'est la
géométrie des points d'approche, pas le réglage du solveur. Détail dans
`sim2real/FUSION.md`.

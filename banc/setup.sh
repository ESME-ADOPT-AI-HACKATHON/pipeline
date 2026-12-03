#!/usr/bin/env bash
# Monte le banc depuis un clone frais. A relancer apres toute modification de
# config.py ou du depot thomas.
#
#   ./setup.sh
#   THOMAS=~/autre/chemin/thomas-main ./setup.sh
#
# Ce que ce script fait, et pourquoi il existe : la scene medicale n'est pas
# suivie dans git, elle se regenere. La reconstruire demande le depot thomas,
# un lien vers ses maillages, et quatre commandes dans le bon ordre avec un
# PYTHONPATH particulier. Sans ce script, chaque nouvelle machine refait le
# meme debogage.
#
# Piege de nommage : pour le banc, SCENE est un FICHIER de scene ; pour
# objets_medicaux.py du depot thomas, SCENE est le DOSSIER ou lire et ecrire.
# On ne l'exporte donc jamais, on le pose uniquement sur la commande qui en a
# besoin.
set -euo pipefail
cd "$(dirname "$0")"
ICI="$PWD"
THOMAS="${THOMAS:-$HOME/thomas_src/thomas-main}"

echo "== verifications"
python3 -c "import mujoco, numpy; print('   mujoco', mujoco.__version__, 'numpy', numpy.__version__)"
[ -d "$THOMAS" ] || { echo "   depot thomas introuvable : $THOMAS
   Le telecharger en ZIP depuis GitHub, puis :
     rm -rf ~/thomas_src && unzip -q thomas-main.zip -d ~/thomas_src
   ou donner le chemin : THOMAS=... ./setup.sh"; exit 1; }
[ -f "$THOMAS/objets/objets_medicaux.py" ] || { echo "   $THOMAS ne ressemble pas au depot thomas"; exit 1; }
echo "   thomas : $THOMAS"

echo "== maillages du G1-D"
ln -sfn "$THOMAS/models/meshes" meshes_g1d
ls meshes_g1d/ >/dev/null || { echo "   le lien meshes_g1d pointe dans le vide"; exit 1; }
echo "   meshes_g1d -> $THOMAS/models/meshes  ($(ls meshes_g1d | wc -l) fichiers)"

echo "== plateau, cylindres de test, keyframe"
python3 build_scene.py >/dev/null

echo "== objets medicaux"
PYTHONPATH="$THOMAS/scene" SCENE="$ICI" python3 "$THOMAS/objets/objets_medicaux.py" >/dev/null

echo "== sangles hors de la scene par defaut"
python3 sans_sangles.py >/dev/null

echo "== fiches de prise"
PYTHONPATH="$THOMAS/scene" python3 fiches_objets.py >/dev/null

echo "== essai a blanc"
SCENE=scene_medicale.xml python3 -c "
import api
c = api.cases()
print('   %d cases, %d references connues' % (len(c), len(api.references())))
print('   ' + ', '.join('%d:%s' % (k, v) for k, v in c.items()))
"

cat <<'FIN'

Banc monte. Ensuite :

  SCENE=scene_medicale.xml python3 marges.py                  jeux dans chaque case
  SCENE=scene_medicale.xml python3 prendre.py                 campagne sur les 9 cases
  SCENE=scene_medicale.xml python3 voir_traj.py 4 --physique --libre --ralenti 3

Depuis le pipeline :

  import os; os.environ["SCENE"] = "scene_medicale.xml"   # AVANT l'import
  import api
  api.saisir({"nom": "rouleau", "case": 8, "xyz": [...], "angle": 0.0})

Avec le harnais a sangles, qui n'est plus la piste retenue mais reste mesurable :

  python3 make_harnais.py
  HARNAIS=1 SCENE=scene_medicale.xml python3 diag_harnais.py
FIN

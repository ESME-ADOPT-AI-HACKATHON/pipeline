# Brancher le banc dans le pipeline voix et vision

## Monter le banc

```
./setup.sh                      # ou THOMAS=~/chemin/thomas-main ./setup.sh
```

La scene medicale n'est pas suivie dans git, elle se regenere. `setup.sh` fait
les quatre etapes dans l'ordre, cree le lien vers les maillages du depot
thomas, et finit par un essai a blanc.

A relancer apres toute modification de `config.py` ou du depot thomas.

## Appeler le banc

```python
import os
os.environ["SCENE"] = "scene_medicale.xml"   # AVANT le premier import
import api

r = api.saisir({"nom": "rouleau", "case": 8,
                "xyz": [0.016, 0.184, 0.554], "angle": 0.0})
if r["tenu"]:
    dire("voila votre rouleau de sparadrap")
```

`api.saisir` fait tout d'un bloc : approche, descente, fermeture, levee, puis
le bras tend l'objet devant le robot. Il ne leve pas d'exception sur un echec
de saisie, c'est `etat` qui le dit.

`api.saisir_case(4)` fait la meme chose sans vision, sur la position nominale
du compartiment. C'est la version a utiliser pour les demos et les essais tant
que la vision n'est pas branchee.

## Ce que la vision doit fournir

```
nom     la reference, telle qu'ecrite dans fiches_objets.json
case    le numero de compartiment, 1 a 9
xyz     le CENTRE de l'objet dans le repere camera, en metres
angle   le lacet de l'objet dans le repere plateau, en degres
```

Pas le point de prise, pas la largeur, pas le serrage : ce sont des proprietes
de la reference et elles sortent de la fiche. La seringue se saisit a 9 mm du
centre de son corps, les ciseaux pres du pivot, et le pont applique cet ecart
lui-meme en le tournant par l'angle detecte.

L'angle doit etre **oriente, modulo 360**, pour la seringue et les ciseaux,
dont le point de prise est decale de 8 et 9 mm : confondre les deux bouts
deplace la visee de 18 mm. Modulo 180 suffit pour les autres.

Pour caler la convention de repere camera :

```
SCENE=scene_medicale.xml python3 vision.py --table
```

imprime, pour chaque objet de la scene, les `xyz` que la vision devrait
rendre. Si les chiffres du pole vision ne ressemblent pas a cette colonne,
c'est la convention qui cloche, pas la detection, et ca se regle avec les deux
constantes en haut de `vision.py` : `CAMERA` et `CONVENTION`.

Pour essayer toute la chaine avant que la vision tourne :

```
SCENE=scene_medicale.xml python3 vision.py --simu
SCENE=scene_medicale.xml python3 vision.py --simu --bruit 10 10
```

## La case 10, perfusion

Une case virtuelle qui ne contient rien et ne sert pas a saisir : elle leve le
bras devant le robot, main en hauteur, pour y accrocher une poche de
perfusion.

```python
api.porter()                      # bras droit, reglages de config.PORTER
api.porter(bras="left")
api.porter(ouverture=0.05)        # main ouverte a 50 mm au lieu de fermee
api.saisir_case(10)               # meme chose, adressee comme une case
api.saisir({"case": 10, ...})     # idem depuis la vision
```

La pose est a x 0.44, y +-0.22, z 0.25 en repere torse : la main a hauteur
d'epaule, bras tendu devant le robot et legerement en diagonale. Erreur d'IK
0.54 mm a droite et 0.39 mm a gauche, coude a -2.2 et -3.0 deg, donc tendu.

Seul l'axe des doigts est contraint, le roulis autour de lui reste libre.
Imposer l'orientation complete coutait toute la portee : le coude pliait a
-52 deg et la main restait a 307 mm de l'epaule pour une portee de 531. Avec
la contrainte partielle la main va a 452 mm et le bras se tend.

Le chemin va du repos directement a la pose, en interpolation articulaire
pure, sans passer par `ciel`. Cette posture est a la verticale des cases :
mesure faite, en passant par elle le TCP monte a x = 323 mm, en plein sur le
plateau qui va de 66 a 334, et le jeu bras/plateau tombe a 77 mm. Sans elle le
bras reste a 233 mm du plateau et ne le survole jamais.

Elle n'est pas dans `config.CASES`, donc elle n'apparait ni dans `marges.py`
ni dans la campagne : il n'y a rien a y mesurer. `api.case_perfusion()` rend
son numero.

Pour la regler, ajouter dans `config.py` :

```python
PORTER = dict(case=10, bras="right", x=0.44, y=0.22, z=0.25, plongee=0.0,
              ouverture=0.0, n_haut=14, pas=70, tenue=600)
```

`plongee` est l'inclinaison de l'axe des doigts sous l'horizontale, en degres,
0 = doigts droit devant. L'enveloppe a ete relevee : la main tient le
millimetre jusqu'a 492 mm de l'epaule, au-dela la portee est epuisee. Le torse
est fixe, il n'y a pas de buste pour aller chercher plus loin.

## Etats rendus

| etat | sens |
| --- | --- |
| `ok` | objet saisi et leve au-dessus du seuil |
| `objet_perdu` | touche puis perdu, ou leve moins que le seuil |
| `pas_de_contact` | la pince s'est fermee sans rien toucher |
| `objet_absent` | aucun corps de ce nom dans la scene |
| `ik_inatteignable` | pose de prise hors de portee |
| `hors_plage_main` | aucun bras ne peut planifier cette prise |
| `case_inconnue` | numero de case absent de `config.CASES` |

`tenu` est le seul booleen qui dit si la personne peut prendre l'objet : il
vaut True quand l'objet est encore dans la pince a la fin du geste de
presentation. Un `objet_perdu` avec `tenu` a True existe, c'est le cas du
rouleau, tenu par 16 contacts mais leve de 21 mm pour un seuil a 25.

## Contraintes a connaitre

- **`SCENE` doit etre posee avant le premier import** de `api`, `tars` ou
  `prendre` : la scene est chargee au niveau module. Elle ne peut plus changer
  ensuite dans le meme processus.
- **Un seul robot par processus, pas de thread.** L'etat MuJoCo est global et
  partage, et `saisir` ecrit dedans pendant toute la trajectoire. Aucune
  lecture concurrente de la scene pendant un appel, sinon on lit des poses de
  milieu de mouvement.
- **`saisir` est bloquant** et dure quelques secondes.
- **`SCENE` veut dire deux choses.** Pour le banc c'est un fichier de scene ;
  pour `objets_medicaux.py` du depot thomas c'est le dossier ou lire et
  ecrire. Ne jamais l'exporter dans l'environnement du pipeline, la poser
  uniquement sur la commande qui en a besoin, comme le fait `setup.sh`.
- **`config.CASES` fige quel objet est dans quelle case**, et `prendre.PRISES`
  en decoule a l'import. `api.cases()` rend cette table. C'est elle que la
  vision est censee remplacer a terme ; aujourd'hui `api.saisir` prend bien la
  case detectee, mais la table de reference reste statique.

## Ce qui marche, et ce qui ne marche pas encore

Cinq cases tiennent l'objet de bout en bout, levee puis presentation :
seringue, serum_phy, pansement_thoracique, doliprane et rouleau.

Restent ouverts :

- **cases 6 et 7**, `TOUCHE L OBJET` dans `marges.py`. `placer_dans_case` du
  depot thomas choisit l'orientation qui maximise le jeu de l'objet dans sa
  case, sans savoir que les mors reclament la largeur de l'objet **plus
  30,2 mm** dans la direction de fermeture. Sur une case longue et etroite, le
  meilleur placement pour l'objet est le pire pour la pince. Le correctif est
  un critere a ajouter cote thomas.
- **case 9**, la presentation sort a 21 mm d'erreur d'IK parce que son
  orientation derive de celle de la prise, tournee de 57,75 deg. A eviter pour
  une demo filmee.
- **harnais a sangles**, mesure infaisable au coin avant du plateau et laisse
  de cote au profit d'un plateau tenu par le bas. `HARNAIS=1` rouvre la scene
  avec les plaques pour qui veut reprendre le sujet.

## Essai visuel

```
SCENE=scene_medicale.xml python3 api.py --vue            les 9 cases puis la 10
SCENE=scene_medicale.xml python3 api.py 4 --vue          une seule
SCENE=scene_medicale.xml python3 api.py porter --vue     la pose perfusion
SCENE=scene_medicale.xml python3 api.py                  sans viewer, juste la table
```

Les colonnes qui comptent sont `tenu`, `pts` apres la levee et `pts_tendu`
apres la presentation. Pour regarder une trajectoire de pres, avec les
marqueurs de visee et le ralenti, `voir_traj.py` reste l'outil :

```
SCENE=scene_medicale.xml python3 voir_traj.py 4 --physique --libre --ralenti 3
```

## Outils restes a la racine

| | |
| --- | --- |
| `marges.py` | jeu des mors dans chaque case, sur la descente |
| `prendre.py` | campagne sur les neuf cases |
| `campagne.py` | taux de reussite et tolerance au mauvais placement |
| `voir_traj.py` | la trajectoire a l'ecran, `--physique --libre --ralenti N` |
| `diag_fermeture.py` | d'ou nait le contact mors/objet a la fermeture |
| `diag_descente.py` | le bras arrive-t-il au point de prise, contre quoi bute-t-il |
| `diag_harnais.py` | jeu bras/sangle sur la sequence complete |
| `diag_portee.py` | pourquoi un point de passage rate |
| `sonde_g1d.py` | sonde un MJCF de G1-D |
| `ranger.py` | range la racine, archive ce qui ne sert plus |

Les `patch_*.py` sont dans `archive/`. Ce sont des traces de migration qui
reecrivent le code source : a lire, jamais a rejouer.

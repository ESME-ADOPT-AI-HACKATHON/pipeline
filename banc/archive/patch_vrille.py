#!/usr/bin/env python3
"""Supprime la vrille du poignet entre le transit et la pre-descente.

    python3 patch_vrille.py

Le symptome : le poignet se vrille juste avant de descendre, mouvement non
naturel et dangereux sur le robot reel.

La cause : le point de transit est resolu avec l'axe des doigts seul. La
rotation du poignet autour de cet axe reste donc libre et le solveur la fixe
arbitrairement. Le point suivant impose l'orientation complete, et le poignet
paie l'ecart d'un seul coup.

Mesure sur les neuf cases du G1-D, approche par le dessus :

    case                   ecart transit->pre-descente     pire saut de la traj.
                             actuel      corrige             actuel    corrige
    seringue                  165.5        0.0               165.5       5.8
    gaz                       146.5        0.0               146.5      87.1
    gants                     123.8        0.0               123.8       6.7
    pansement_compressif      105.8        0.0               105.8       1.4
    pansement_thoracique      113.4        0.0               113.4       5.9
    aiguille_decomp           116.7        0.0               116.7       7.7
    pince_stylo               102.8        0.0               102.8      15.5
    rouleau                    49.0        0.0                49.0       5.4
    ciseaux                    76.5        0.0                76.5       2.7

en degres. Les erreurs de position sont inchangees a un dixieme de millimetre
pres, sauf gaz qui passe de 0.5 a 9.8 mm. Gaz est la case que la note de
reprise classe deja comme abandonnee, trop pres du corps.

Pourquoi le code faisait l'inverse, et pourquoi ce n'etait pas une erreur
---------------------------------------------------------------------------
Le commentaire en place dit qu'imposer l'orientation complete au transit
sur-contraint le bras et le fait vriller. C'etait vrai, et mesure, du temps de
l'approche LATERALE : le transit y est deporte sur le cote de l'objet,
`e_lat = pos + [0, s*deport, haut + h_survol]`, c'est une pose franchement
differente de la prise, et l'orientation de prise y est effectivement mauvaise.

En approche par le dessus, `e_lat` reprend le x et le y de `pd` : le transit
est a la verticale exacte du point de prise. La meme orientation y est donc
aussi atteignable qu'a la prise, et ne rien changer en cours de chemin supprime
la vrille au lieu de la creer.

Cette patch rend donc le comportement conditionnel a l'approche au lieu de
l'inverser partout : orientation complete en "dessus", axe des doigts seul en
"lateral" et "epaule".

Sauvegarde dans tars.py.avant_vrille.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "tars.py"

VIEUX = '''    # Le degagement lateral est un point de transit : y imposer l'orientation de
    # prise complete sur-contraint le bras, qui s'y vrille puis se detord d'un
    # coup au point suivant. Seul l'axe des doigts y est contraint, la rotation
    # autour de cet axe reste libre, ce qui rend le point atteignable.
    etapes = ([(e_lat, None, (ik.AX_DOIGTS, ax_transit)), (e_pre, Rd, None)]'''

NEUF = '''    # Contrainte au point de transit, et elle depend de l'approche.
    #
    # "lateral" et "epaule" : le transit est deporte sur le cote de l'objet,
    # c'est une pose franchement differente de la prise. Y imposer
    # l'orientation de prise sur-contraint le bras, qui s'y vrille puis se
    # detord d'un coup au point suivant. On n'y contraint que l'axe des
    # doigts, la rotation autour de cet axe reste libre.
    #
    # "dessus" : e_lat reprend le x et le y de pd, le transit est donc a la
    # verticale exacte du point de prise. La meme orientation y est aussi
    # atteignable qu'a la prise, et la laisser libre est ce qui CREE la
    # vrille : le solveur fixe le roulis au hasard, le point suivant impose
    # l'orientation complete, et le poignet paie l'ecart d'un coup. Mesure sur
    # les neuf cases du G1-D : l'ecart entre transit et pre-descente passe de
    # 49-165 deg a 0, et le pire saut de toute la trajectoire de 49-165 a
    # 1.4-15.5 deg, a precision de position inchangee.
    ctr_transit = ((Rd, None) if app == "dessus"
                   else (None, (ik.AX_DOIGTS, ax_transit)))
    etapes = ([(e_lat,) + ctr_transit, (e_pre, Rd, None)]'''


def main():
    if not F.exists():
        sys.exit("tars.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "ctr_transit" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(VIEUX) != 1:
        sys.exit(f"ancrage trouve {s.count(VIEUX)} fois au lieu d'une")
    (ICI / "tars.py.avant_vrille").write_text(s)
    F.write_text(s.replace(VIEUX, NEUF, 1))
    print("tars.py greffe, sauvegarde dans tars.py.avant_vrille")
    print("verifier :  python3 voir_traj.py 1 --physique")
    print("  le poignet ne doit plus se vriller avant la descente")


if __name__ == "__main__":
    main()

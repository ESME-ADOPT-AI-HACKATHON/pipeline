# Memo

## Lancer
    python3 tars.py                   # les 7 objets, table, sans affichage
    python3 tars.py flacon --vue      # un objet, avec le viewer
    python3 tars.py flacon garrot     # plusieurs objets, sans affichage

## Modifier la geometrie  -> rebuild obligatoire
Editer config.py puis :
    python3 build_scene.py && python3 tars.py

    PLATEAU   pos=(x, y, z) dans le repere du torse, hx/hy demi-dimensions,
              rebord = demi-hauteur des parois
    CEINTURE  pos dans le repere du bassin, ys = position des logements
    OBJETS    dims = demi-dimensions, diam = diametre de prehension,
              comp = compartiment cible
    CANETTES  n, r, demi_h

## Modifier la prise  -> pas de rebuild
Editer config.py puis directement :
    python3 tars.py flacon --vue

    PRISE["dzg"]     hauteur de prise au-dessus du centre, global
    DZG["objet"]     idem, par objet, prioritaire
    PRISE["marge"]   marge laterale a l'approche, global
    MARGE["objet"]   idem, par objet, prioritaire
    APPROCHE["objet"]  "lateral" (defaut) ou "epaule"
    PRISE["serrage"] surplus de fermeture au-dela du contact

## Regle
Geometrie du materiel = build_scene. Parametres de prise = directement tars.py.

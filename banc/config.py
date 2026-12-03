# Banc T.A.R.S.-Med : toutes les cotes du materiel se reglent ici.
# Repere plateau et ceinture : celui de leur corps parent (torse, bassin).

PLATEAU = dict(pos=(0.20, 0.0, -0.13), hx=0.134, hy=0.195,
               rebord=0.015, cloison=0.010,
               haut_rebord=0.020, haut_cloison=0.020, densite=600)

# Plateau a 9 compartiments. Cotes INTERIEURES relevees par le pole vision le
# 2 decembre 2026, en metres. Repere du releve : u lateral, 0 au bord DROIT du
# robot ; v profondeur, 0 au bord cote robot, celui de la rangee Gaz/Gants.
# Interieur 0.390 x 0.268, bord de 15 mm, cloisons de 10 mm.
CASES = {
    1: dict(nom="seringue",             u=(0.000, 0.058), v=(0.000, 0.185)),
    2: dict(nom="libre_2",              u=(0.068, 0.149), v=(0.000, 0.070)),
    3: dict(nom="gants",                u=(0.159, 0.242), v=(0.000, 0.070)),
    4: dict(nom="serum_phy",            u=(0.252, 0.390), v=(0.000, 0.163)),
    5: dict(nom="pansement_thoracique", u=(0.068, 0.173), v=(0.085, 0.185)),
    6: dict(nom="gaz",                  u=(0.183, 0.242), v=(0.085, 0.185)),
    7: dict(nom="doliprane",            u=(0.000, 0.173), v=(0.195, 0.268)),
    8: dict(nom="rouleau",              u=(0.183, 0.240), v=(0.195, 0.268)),
    9: dict(nom="ciseaux",              u=(0.250, 0.390), v=(0.173, 0.268)),
}

# Pince Dex1-1, mesure sur les meshes officiels, pas sur la fiche catalogue.
#   ouverture(q) = 2q + 0.04588, pour q de -0.023 a 0.0245, soit 0 a 94.9 mm
#   emprise des mors = 0.029 m d'epaisseur x (ouverture + 0.032) m
#   74 mm d'engagement avant que le corps de la pince n'atteigne une cloison
PINCE = dict(q_min=-0.03, q_max=0.041, ouverture_0=0.0,
             ouverture_max=0.08194, mors_epaisseur=0.029, mors_hors_tout=0.0302,
             mors_longueur=0.066, engagement=0.074, jeu=0.004)

# Cylindres de test, un par case, dimensionnes sur l'ouverture utilisable.
CYL = dict(jeu_objet=0.008, diam_min=0.020, diam_max=0.060,
           elancement=2.2, h_min=0.050, h_max=0.090, densite=400,
           rgba="0.85 0.55 0.25 1")

# Hauteur de transit, absolue, au-dessus du fond du plateau. Remplace
# h_survol, qui se comptait au-dessus du sommet de chaque objet.
TRANSIT = 0.08

CEINTURE = dict(pos=(-0.145, 0.0, 0.015), demi=0.038, prof=0.040,
                paroi=0.004, ys=(-0.094, 0.0, 0.094), densite=500)

# L'ordre fixe l'ordre des degres de liberte dans la keyframe. Ajouter a la fin.
# diam = diametre de prehension, sert a choisir le taux de fermeture des doigts.
OBJETS = [
    dict(nom="bistouri", comp="comp_1", forme="box", dims=(0.075, 0.0075, 0.005),
         diam=0.015, masse=0.030, rgba="0.85 0.86 0.90 1"),
    dict(nom="gaze", comp="comp_4", forme="box", dims=(0.050, 0.040, 0.008),
         diam=0.016, masse=0.020, rgba="0.95 0.95 0.90 1"),
    dict(nom="garrot", comp="comp_3", forme="cylinder", dims=(0.025, 0.020),
         diam=0.050, masse=0.080, rgba="0.80 0.20 0.20 1"),
    dict(nom="flacon", comp="comp_2", forme="cylinder", dims=(0.018, 0.045),
         diam=0.036, masse=0.120, rgba="0.40 0.70 0.90 1"),
]

CANETTES = dict(n=3, r=0.033, demi_h=0.0575, masse=0.330, rgba="0.80 0.75 0.20 1")

PRISE = dict(dzg=0.0, marge=0.0, serrage=0.0244, contact="renforce",
             deport=0.28, h_survol=0.25, h_pre=0.03, h_levee=0.15, ouverture_bras=0.9)

CONTACT_OBJET = dict(condim=4, friction=(1.0, 0.02, 0.001))
CONTACT_MAIN = dict(condim=6, friction=(2.0, 0.05, 0.002))

# Keyframe "stand" du G1-D : bras gauche 7, pince gauche 2, bras
# droit 7, pince droite 2, soit 18 ddl. Ni base libre, ni jambes,
# ni taille : le torse du G1-D est fixe par construction. Les
# pinces sont a mi-course, 41 mm : sur ce modele q = 0 est pince
# FERMEE. Ne pas modifier a la main.
QPOS_ROBOT = "0.2 0.2 0 1.28 0 0 0 0.0205 0.0205 0.2 -0.2 0 1.28 0 0 0 0.0205 0.0205"

# Direction d'approche par objet. "lateral" = par l'exterieur du corps (defaut),
# "epaule" = dans l'axe epaule-objet, valable seulement pour les objets eloignes.
APPROCHE = {}   # approche par case, voir prendre.PRISES

# Hauteur de prise au-dessus du centre de l'objet, par objet. Defaut PRISE["dzg"].
# Un objet court doit etre saisi bas, sinon la main se ferme au-dessus de lui.
DZG = {}        # prise a mi-hauteur sur toutes les cases

# Echantillonnage de la trajectoire : points par segment, pas de simu par point.
TRAJ = dict(points=12, pas=10)

# Marge laterale a l'approche, par objet. Plus la valeur est grande, plus la main
# passe loin du pouce. Defaut PRISE["marge"].
MARGE = {}

# Serrage par objet, en taux sur la course de la pince (0.08194 m sur le
# G1-D) : 0.0122 = 1 mm, 0.0244 = 2 mm. Passe devant la fiche du pole objets.
# gaz : la fiche dit 1e-9, la compresse etant molle en vrai ; ici elle est
# rigide, donc sans serrage elle glisse des que le bras bouge.
SERRAGE = {"gaz": 0.0488}

# Position de l'objet par rapport au TCP, dans le repere de la main, a la descente.
# Mesuree avec carte.py. Quand elle est definie, elle remplace MARGE pour cet objet
# et supprime la translation de placement.
POCHE = {}

# Pilote de main. "dex1_mujoco" pour le banc, "dex1_dds" sur le robot
# une fois le canal RS-485 ecrit.
PILOTE_MAIN = "dex1d_mujoco"

# Hauteur des postures d'approche au-dessus du fond du plateau. Le bras
# monte la, se deplace a l'horizontale jusqu'au-dessus de la case, puis
# descend. 0.20 verifie sans collision sur les neuf cases.
HAUT_APPROCHE = 0.20

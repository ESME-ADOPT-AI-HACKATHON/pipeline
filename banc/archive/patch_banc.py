#!/usr/bin/env python3
"""Passe config.py et build_scene.py au plateau a 9 cases + cylindres de test.

    python3 patch_banc.py

Sauvegarde chaque fichier en .dex3. N'ecrit rien si un motif est introuvable.
"""
import re, shutil, sys

PLATEAU = '''PLATEAU = dict(pos=(0.20, 0.0, -0.13), hx=0.134, hy=0.195,
               rebord=0.015, cloison=0.010,
               haut_rebord=0.030, haut_cloison=0.020, densite=600)

# Plateau a 9 compartiments. Cotes INTERIEURES relevees par le pole vision le
# 2 decembre 2026, en metres. Repere du releve : u lateral, 0 au bord DROIT du
# robot ; v profondeur, 0 au bord cote robot, celui de la rangee Gaz/Gants.
# Interieur 0.390 x 0.268, bord de 15 mm, cloisons de 10 mm.
CASES = {
    1: dict(nom="seringue",             u=(0.000, 0.058), v=(0.000, 0.185)),
    2: dict(nom="gaz",                  u=(0.068, 0.149), v=(0.000, 0.070)),
    3: dict(nom="gants",                u=(0.159, 0.242), v=(0.000, 0.070)),
    4: dict(nom="pansement_compressif", u=(0.252, 0.390), v=(0.000, 0.163)),
    5: dict(nom="pansement_thoracique", u=(0.068, 0.173), v=(0.085, 0.185)),
    6: dict(nom="aiguille_decomp",      u=(0.183, 0.242), v=(0.085, 0.185)),
    7: dict(nom="pince_stylo",          u=(0.000, 0.173), v=(0.195, 0.268)),
    8: dict(nom="rouleau",              u=(0.183, 0.240), v=(0.195, 0.268)),
    9: dict(nom="ciseaux",              u=(0.250, 0.390), v=(0.173, 0.268)),
}

# Pince Dex1-1, mesure sur les meshes officiels, pas sur la fiche catalogue.
#   ouverture(q) = 2q + 0.04588, pour q de -0.023 a 0.0245, soit 0 a 94.9 mm
#   emprise des mors = 0.029 m d'epaisseur x (ouverture + 0.032) m
#   74 mm d'engagement avant que le corps de la pince n'atteigne une cloison
PINCE = dict(q_min=-0.023, q_max=0.0245, ouverture_0=0.04588,
             ouverture_max=0.0949, mors_epaisseur=0.029, mors_hors_tout=0.032,
             mors_longueur=0.066, engagement=0.074, jeu=0.004)

# Cylindres de test, un par case, dimensionnes sur l'ouverture utilisable.
CYL = dict(jeu_objet=0.008, diam_min=0.020, diam_max=0.060,
           elancement=2.2, h_min=0.050, h_max=0.090, densite=400,
           rgba="0.85 0.55 0.25 1")

# Hauteur de transit, absolue, au-dessus du fond du plateau. Remplace
# h_survol, qui se comptait au-dessus du sommet de chaque objet.
TRANSIT = 0.20
'''

QPOS = ('''# Keyframe "stand" du G1 : base libre 7, jambes et taille 15, bras gauche 7,
# pince gauche 2, bras droit 7, pince droite 2. Les pinces sont au repos,
# q = 0, soit 45.9 mm d'ouverture. Ne pas modifier a la main.
QPOS_ROBOT = ("0 0 0.79 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0.2 0.2 0 1.28 "
              "0 0 0 0 0 0.2 -0.2 0 1.28 0 0 0 0 0")
''')


GEN = '''def _xy(u, v):
    """Releve (u lateral depuis le bord droit du robot, v profondeur depuis le
    bord cote robot) vers le repere du plateau : x avant, y gauche."""
    return -C.PLATEAU["hx"] + v, -C.PLATEAU["hy"] + u


def geom_case(k):
    """(W, D, ouverture_max, angle_mors_deg, diam_cyl, haut_cyl), en metres.

    Les mors font 29 mm d'epaisseur sur (ouverture + 32) mm de large : on les
    presente en travers, le petit cote de la case prenant l'epaisseur. L'angle
    vaut 0 quand l'ouverture se fait selon u, 90 quand elle se fait selon v.
    """
    c, K, Q = C.CASES[k], C.CYL, C.PINCE
    W, D = c["u"][1] - c["u"][0], c["v"][1] - c["v"][0]
    ouv = min(Q["ouverture_max"], max(W, D) - 2 * Q["jeu"] - Q["mors_hors_tout"])
    # le cylindre est borne par l'ouverture utile ET par le petit cote de la
    # case : un objet plus large que sa case ne rentre pas, meme si les mors
    # pouvaient s'ouvrir davantage.
    dia = min(ouv - K["jeu_objet"], min(W, D) - 2 * K["jeu_objet"])
    dia = max(K["diam_min"], min(K["diam_max"], dia))
    h = min(K["h_max"], max(K["h_min"], K["elancement"] * dia))
    return W, D, ouv, (0 if W >= D else 90), dia, h


def gen_plateau():
    P = C.PLATEAU
    hx, hy, dn = P["hx"], P["hy"], P["densite"]
    er, ec = P["rebord"] / 2, P["cloison"] / 2
    hr, hc = P["haut_rebord"] / 2, P["haut_cloison"] / 2
    e = [boite("plat_fond", (hx, hy, 0.005), (0, 0, -0.005), GRIS, dn),
         boite("plat_ar", (er, hy + 2 * er, hr), (-hx - er, 0, hr), GRIS, dn),
         boite("plat_av", (er, hy + 2 * er, hr), (hx + er, 0, hr), GRIS, dn),
         boite("plat_d", (hx, er, hr), (0, -hy - er, hr), GRIS, dn),
         boite("plat_g", (hx, er, hr), (0, hy + er, hr), GRIS, dn)]
    LA, PR, eps = 2 * hy, 2 * hx, 1e-9
    for k in sorted(C.CASES):
        (u0, u1), (v0, v1) = C.CASES[k]["u"], C.CASES[k]["v"]
        x0, y0 = _xy(u0, v0); x1, y1 = _xy(u1, v1)
        cx, cy, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        if v0 > eps:
            e.append(boite(f"c{k}_ar", (ec, dy, hc), (x0 - ec, cy, hc), GRIS2, dn))
        if v1 < PR - eps:
            e.append(boite(f"c{k}_av", (ec, dy, hc), (x1 + ec, cy, hc), GRIS2, dn))
        if u0 > eps:
            e.append(boite(f"c{k}_d", (dx, ec, hc), (cx, y0 - ec, hc), GRIS2, dn))
        if u1 < LA - eps:
            e.append(boite(f"c{k}_g", (dx, ec, hc), (cx, y1 + ec, hc), GRIS2, dn))
        e.append(f'<site name="comp_{k}" pos="{cx:.4f} {cy:.4f} 0.010" '
                 f'size="0.012" group="0"/>')
    ecrire("plateau.xml", "plateau", "plateau", P["pos"], e)


'''

LIBRES = '''def libres():
    """Un cylindre de test par case. Renvoie le format attendu par gen_libres."""
    K, L = C.CYL, []
    for k in sorted(C.CASES):
        _W, _D, _o, _a, dia, h = geom_case(k)
        masse = round(K["densite"] * np.pi * (dia / 2) ** 2 * h, 4)
        L.append((C.CASES[k]["nom"],
                  f'type="cylinder" size="{dia / 2:.4f} {h / 2:.4f}"',
                  h / 2, f"comp_{k}", masse, K["rgba"]))
    return L


'''


DUMP = '''def dump_cases():
    """Table des cases pour les poles vision et trajectoire."""
    import json
    d = {"unites": "m",
         "repere": "plateau : x avant, y a gauche du robot, z en haut",
         "plateau_dans_torse": list(C.PLATEAU["pos"]), "cases": {}}
    ligne = "{:<22}{:<9}{:>8}{:>9}{:>9}{:>7}{:>8}"
    print()
    print(ligne.format("case", "bras", "x", "y", "ouv_mm", "angle", "cyl_mm"))
    for k in sorted(C.CASES):
        W, D, ouv, ang, dia, h = geom_case(k)
        x, y = _xy(sum(C.CASES[k]["u"]) / 2, sum(C.CASES[k]["v"]) / 2)
        xt, yt = C.PLATEAU["pos"][0] + x, C.PLATEAU["pos"][1] + y
        bras = "gauche" if y > 0 else "droite"
        d["cases"][k] = dict(nom=C.CASES[k]["nom"], site="comp_%d" % k,
                             centre_plateau=[round(x, 4), round(y, 4)],
                             centre_torse=[round(xt, 4), round(yt, 4)], bras=bras,
                             taille=[round(W, 4), round(D, 4)],
                             ouverture_max=round(ouv, 4), angle_mors=ang,
                             cylindre=[round(dia, 4), round(h, 4)])
        print(ligne.format(C.CASES[k]["nom"], bras, "%.3f" % xt, "%.3f" % yt,
                           "%.0f" % (ouv * 1000), ang, "%.0f" % (dia * 1000)))
    json.dump(d, open("cases.json", "w"), indent=2)
    print("cases.json ecrit")


'''


def un(motif, neuf, t, etiq):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=re.S)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq} remplace")
    return t2


def main():
    c = open("config.py").read()
    c = un(r'PLATEAU = dict\(.*?densite=\d+\)\n', PLATEAU, c, "PLATEAU + CASES + PINCE + CYL")
    c = un(r'QPOS_ROBOT = \(.*?\)\n', QPOS, c, "QPOS_ROBOT")
    shutil.copy("config.py", "config.py.dex3"); open("config.py", "w").write(c)

    b = open("build_scene.py").read()
    b = un(r'def gen_plateau\(\):.*?\ndef gen_ceinture\(\):', GEN + "def gen_ceinture():", b, "gen_plateau")
    b = un(r'def libres\(\):.*?\ndef gen_libres\(', LIBRES + "def gen_libres(", b, "libres")
    # l'assert d'origine se declenche quand la keyframe contient deja la valeur
    # a ecrire, ce qui fait echouer build_scene.py sur un clone frais.
    b = un(r'    s2 = re\.sub\(r\'\(qpos="\)\[\^"\]\*\("\)\'.*?\n    assert s2 != s, "keyframe introuvable dans g1_tars\.xml"\n',
           '    s2, n = re.subn(r\'(qpos=")[^"]*(")\', lambda mo: mo.group(1) + q + mo.group(2),\n'
           '                    s, count=1)\n'
           '    assert n == 1, "keyframe introuvable dans g1_tars.xml"\n',
           b, "assert gen_keyframe")
    if "cases.json" not in b:
        b = un(r'\nif __name__ == "__main__":', "\n" + DUMP + 'if __name__ == "__main__":',
               b, "dump_cases")
        b = b.replace("    build()\n", "    build()\n    dump_cases()\n")
    shutil.copy("build_scene.py", "build_scene.py.dex3"); open("build_scene.py", "w").write(b)

    # plus de canettes : le fichier genere serait vide et MuJoCo refuse un
    # include vide. La ceinture, elle, reste dans g1_tars.xml.
    sc = open("scene_tars.xml").read()
    if "canettes.xml" in sc:
        shutil.copy("scene_tars.xml", "scene_tars.xml.dex3")
        sc = re.sub(r'[ \t]*<include file="canettes\.xml"\s*/>\n', "", sc)
        open("scene_tars.xml", "w").write(sc)
        print("  include canettes.xml retire de scene_tars.xml")
    print("config.py, build_scene.py et scene_tars.xml patches, sauvegardes en .dex3")


if __name__ == "__main__":
    main()

import re, pathlib, mujoco, numpy as np, config as C

GRIS, GRIS2, NOIR = "0.75 0.76 0.78 1", "0.65 0.66 0.68 1", "0.22 0.23 0.26 1"

def boite(n, s, p, rgba, dn):
    return (f'<geom name="{n}" type="box" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" '
            f'pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" rgba="{rgba}" density="{dn}"/>')

def ecrire(fichier, nom, corps, pos, elems):
    pathlib.Path(fichier).write_text(
        f'<mujoco model="{nom}">\n  <body name="{corps}" '
        f'pos="{pos[0]} {pos[1]} {pos[2]}">\n    ' + "\n    ".join(elems)
        + "\n  </body>\n</mujoco>\n")

def _xy(u, v):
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


def gen_ceinture():
    B = C.CEINTURE; W, D, w, dn = B["demi"], B["prof"], B["paroi"], B["densite"]
    e = [boite("ceint_dos", (0.010, 0.140, D), (W + w, 0, 0), NOIR, dn)]
    for i, y in enumerate(B["ys"], 1):
        e += [boite(f"ceint{i}_fond", (W, W, w), (0, y, -D), NOIR, dn),
              boite(f"ceint{i}_av", (w, W, D), (-(W + w), y, 0), NOIR, dn),
              boite(f"ceint{i}_g", (W, w, D), (0, y + W + w, 0), NOIR, dn),
              boite(f"ceint{i}_d", (W, w, D), (0, y - W - w, 0), NOIR, dn)]
        e.append(f'<site name="ceint_{i}" pos="0 {y:.4f} {-D + w:.4f}" '
                 f'size="0.010" group="0"/>')
    ecrire("ceinture.xml", "ceinture", "ceinture", B["pos"], e)

def demi_h(o):
    return o["dims"][2] if o["forme"] == "box" else o["dims"][1]

def libres():
    """Un cylindre de test par case. Renvoie le format attendu par gen_libres."""
    K, L = C.CYL, []
    for k in sorted(C.CASES):
        _W, _D, _o, _a, dia, h = geom_case(k)
        masse = round(K["densite"] * np.pi * (dia / 2) ** 2 * h, 4)
        L.append((C.CASES[k]["nom"],
                  f'type="cylinder" size="{dia / 2:.4f} {h / 2:.4f}"',
                  h / 2, f"comp_{k}", masse, K["rgba"]))
    return L


def gen_libres(positions):
    co = C.CONTACT_OBJET
    f = " ".join(str(x) for x in co["friction"])
    blocs = {"objets.xml": [], "canettes.xml": []}
    for (nom, geom, _, _, masse, rgba), p in zip(libres(), positions):
        cible = "canettes.xml" if nom.startswith("canette") else "objets.xml"
        blocs[cible].append(
            f'  <body name="{nom}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">\n'
            f'    <freejoint name="{nom}_free"/>\n'
            f'    <geom name="{nom}_g" {geom} mass="{masse}" rgba="{rgba}"\n'
            f'          condim="{co["condim"]}" friction="{f}"/>\n  </body>')
    for fich, b in blocs.items():
        pathlib.Path(fich).write_text(
            f'<mujoco model="{fich[:-4]}">\n' + "\n".join(b) + "\n</mujoco>\n")

def gen_keyframe(positions):
    q = C.QPOS_ROBOT + " " + " ".join(
        f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} 1 0 0 0" for p in positions)
    p = pathlib.Path("g1_tars.xml"); s = p.read_text()
    s2, n = re.subn(r'(qpos=")[^"]*(")', lambda mo: mo.group(1) + q + mo.group(2),
                    s, count=1)
    assert n == 1, "keyframe introuvable dans g1_tars.xml"
    p.write_text(s2)

def build():
    gen_plateau(); gen_ceinture()
    n = len(libres())
    provisoire = [(0.60, 0.0, 1.50 + 0.1 * i) for i in range(n)]
    gen_libres(provisoire); gen_keyframe(provisoire)
    m = mujoco.MjModel.from_xml_path("scene_tars.xml")
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    final = []
    for nom, geom, hh, site, masse, rgba in libres():
        sp = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)].copy()
        creux = 0.010 if site.startswith("comp") else 0.0
        final.append((sp[0], sp[1], sp[2] - creux + hh + 0.001))
    gen_libres(final); gen_keyframe(final)
    m = mujoco.MjModel.from_xml_path("scene_tars.xml")
    print(f"scene reconstruite : nq={m.nq} nu={m.nu} {len(final)} corps libres")
    for (nom, *_), p in zip(libres(), final):
        print(f"  {nom:10} {np.round(p, 3)}")

def dump_cases():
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


if __name__ == "__main__":
    build()
    dump_cases()

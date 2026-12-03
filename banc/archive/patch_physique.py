#!/usr/bin/env python3
"""Branche l'approche en trois etapes dans l'execution avec physique.

    python3 patch_physique.py

prendre.py joue maintenant le mouvement complet : bras le long du corps,
T-pose, ciel, au-dessus de la case, descente, prise, levee. Le cylindre est
reellement saisi et souleve.

Deux details qui ont demande d'etre mesures :

  - 80 pas de simulation par pose d'approche. A 12 pas, le bras traversait le
    plateau en 1,1 seconde de temps simule : il fouettait et renversait cinq
    objets sur neuf, inclinaisons jusqu'a 103 degres. A 40 pas deux cases
    restaient par terre, a 80 une seule.
  - pince pre-ouverte a diametre plus 12 mm AVANT de bouger, sinon les mors
    frolent le cylindre en descendant au-dessus de la case.

Monter HAUT_APPROCHE de 0.20 a 0.26 a ete essaye : ca degrade, les deux cases
testees passent de saisies a sans contact. La hauteur reste a 0.20.

Mesure sur quatre cases apres patch : pansement compressif 75 mm de levee,
ciseaux 82 mm, rouleau 36 mm, tous OK ; aiguille_decomp bascule encore.

Sauvegarde en .physique.
"""
import re, shutil, sys

SEQ = '''    rampe = c.rampe
    N = pl["ns"]
    ip = pl.get("i_prise", N + 2)
    # Pince pre-ouverte avant de bouger, sinon les mors frolent le cylindre.
    x_pre = MAINS[side].serrer_a(min(0.094, pl.get("diam", 0.03) + 0.012))[0]
    x_pre = 0.0 if x_pre is None else x_pre
    for _a, _x in c_doigts(side, x_pre).items():
        D.ctrl[_a] = _x
    # Approche en trois etapes. 80 pas par pose : a 12 le bras fouettait et
    # renversait cinq objets sur neuf, a 40 il en renversait deux.
    if pl.get("case") is not None:
        for q in approche(side, pl["case"], po[0])[0]:
            rampe(q, 80, 0)
        rampe(po[0], 200, 120)
    rampe(po[1], 350, 150)
    for q in po[2:ip]:
        rampe(q, 45, 0)
    rampe(po[ip], 200, 150)
    rampe(c_doigts(side, pl["ff"]), 350, 250)
    for q in po[ip + 1:]:
        rampe(q, 45, 0)
    rampe(po[-1], 10, 400)
'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    t = open("tars.py").read()
    if "def approche(" not in t:
        sys.exit("ARRET : lancer patch_approche.py avant. Rien ecrit.")
    if 'pl.get("case")' in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    t = un(r'    rampe = c\.rampe\n    N = pl\["ns"\]\n    ip = pl\.get.*?\n    rampe\(po\[-1\], 10, 400\)\n',
           SEQ, t, "tars.py : executer joue l'approche, 80 pas par pose")
    shutil.copy("tars.py", "tars.py.physique"); open("tars.py", "w").write(t)

    p = open("prendre.py").read()
    if 'pl["case"] = case' in p:
        print("  (prendre.py deja patche)")
    else:
        p = un(r'    pl = T\.plan_prise\(pos, asdict\(prise\)\)\n',
               '    pl = T.plan_prise(pos, asdict(prise))\n'
               '    pl["case"] = case        # pour que executer joue l\'approche\n',
               p, "prendre.py : le numero de case passe au plan")
        shutil.copy("prendre.py", "prendre.py.physique"); open("prendre.py", "w").write(p)
    print("tars.py et prendre.py patches, sauvegardes en .physique")


if __name__ == "__main__":
    main()

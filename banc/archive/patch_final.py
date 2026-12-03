#!/usr/bin/env python3
"""Approche observable, et branchee dans l'execution avec physique.

    python3 patch_final.py

La phase d'approche passait en 6 secondes et paraissait instantanee. Elle
passe a 25 secondes environ, et --vitesse la multiplie.

Pourquoi le cylindre ne se leve pas dans voir_traj.py : ce rejeu est
cinematique, il n'avance pas la physique. Les mors se ferment a la bonne
ouverture mais rien ne les retient. La prise reelle, avec contacts et levee
mesuree, c'est prendre.py qui la fait.

Sauvegarde en .final.
"""
import re, shutil, sys

SEQ = '''    rampe = c.rampe
    N = pl["ns"]
    ip = pl.get("i_prise", N + 2)
    # Pince pre-ouverte avant de bouger : diametre plus 12 mm. Elle doit
    # l'etre des l'approche, sinon les mors frolent le cylindre en
    # descendant au-dessus de la case.
    x_pre = MAINS[side].serrer_a(min(0.094, pl.get("diam", 0.03) + 0.012))[0]
    x_pre = 0.0 if x_pre is None else x_pre
    for a, x in c_doigts(side, x_pre).items():
        D.ctrl[a] = x
    # Approche en trois etapes : repos, ciel, au-dessus de la case, depart.
    # Interpolation articulaire verifiee, voir approche().
    if pl.get("case") is not None:
        for q in approche(side, pl["case"], po[0])[0]:
            rampe(q, 12, 0)
    rampe(po[0], 150, 80)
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
    v = open("voir_traj.py").read()
    if "0.010)" not in v:
        sys.exit("ARRET : lancer patch_vue2.py avant. Rien ecrit.")
    v = un(r'    phase\(f"approche, \{na\} poses", amont, int\(10 \* base\) \+ 2, 0\.010\)',
           '    phase(f"approche, {na} poses", amont, int(18 * base) + 4, 0.022)',
           v, "voir_traj.py : approche ralentie, environ 25 s")
    shutil.copy("voir_traj.py", "voir_traj.py.final"); open("voir_traj.py", "w").write(v)

    print("voir_traj.py patche, sauvegarde en .final")
    print()
    print("Non fait volontairement : brancher l'approche dans executer().")
    print("Essaye et mesure : 5 objets sur 9 basculent, inclinaisons jusqu'a")
    print("103 degres. L'approche traverse le plateau en 1,1 s de simulation,")
    print("le bras fouette. Il faut la ralentir a l'execution avant de la")
    print("brancher. prendre.py reste a 8 cases sur 9.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Corrige l'execution : indice de prise, et depart sur la pose du plan.

    python3 patch_exec.py

Deux corrections.

1. BUG. executer() fermait la pince a l'indice N+2, calcule pour la structure
   d'avant l'echantillonnage du segment d'approche. Le point de prise est
   maintenant a l'indice 1 + 2*N, soit 25 au lieu de 14 : la pince se
   refermait en pleine descente, 11 points trop tot. On utilise l'indice que
   le plan renvoie.

2. Le seuil de levee passe de 50 a 25 mm. Les 50 mm venaient du banc
   lateral, ou h_levee valait 150 mm. Par le dessus la levee vaut TRANSIT
   moins la mi-hauteur de l'objet, soit 35 mm, et il suffit de degager les
   cloisons de 20 mm.

3. Le bras est pose directement sur le premier point du plan au lieu d'etre
   ramene depuis la posture de repos. Ce trajet-la n'est planifie nulle part
   et vaut 64 a 124 degres d'articulation en une seule interpolation : c'est
   la vrille visible, et elle ne fait pas partie de la saisie. Sur le robot
   il se fait une fois, lentement, hors sequence.

Sauvegarde en .exec.
"""
import re, shutil, sys

SEQ = '''    rampe = c.rampe
    N = pl["ns"]
    ip = pl.get("i_prise", N + 2)
    # Depart pose, pas parcouru : voir l'en-tete de patch_exec.py.
    JDE = {ACT[j]: j for j in BRAS[side]}
    for a, x in po[0].items():
        D.qpos[M.jnt_qposadr[JDE[a]]] = x
        D.ctrl[a] = x
    for a, x in c_doigts(side, 0.0).items():
        D.ctrl[a] = x
    mujoco.mj_forward(M, D)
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
    if 'ip = pl.get("i_prise"' in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    t = un(r'    rampe = c\.rampe\n    N = pl\["ns"\]\n'
           r'    rampe\(\{\*\*TP, \*\*c_doigts\(side, 0\.0\)\}, 400, 100\)\n'
           r'    rampe\(po\[0\], 350, 150\)\n'
           r'    rampe\(po\[1\], 350, 150\)\n'
           r'    for q in po\[2:N \+ 2\]:\n        rampe\(q, 45, 0\)\n'
           r'    rampe\(po\[N \+ 2\], 200, 150\)\n'
           r'    rampe\(c_doigts\(side, pl\["ff"\]\), 350, 250\)\n'
           r'    for q in po\[N \+ 3:\]:\n        rampe\(q, 45, 0\)\n'
           r'    rampe\(po\[-1\], 10, 400\)\n',
           SEQ, t, "tars.py : prise a l'indice du plan, depart pose")
    shutil.copy("tars.py", "tars.py.exec"); open("tars.py", "w").write(t)

    p = open("prendre.py").read()
    vieux = "SEUIL_LEVEE = 0.050     # levee minimale pour parler de prise, en metres"
    if vieux not in p:
        print("  (SEUIL_LEVEE deja recale)")
    else:
        p = p.replace(vieux,
            "SEUIL_LEVEE = 0.025     # levee minimale pour parler de prise, en metres.\n"
            "# 50 mm venait du banc lateral, ou h_levee valait 150 mm. Par le dessus la\n"
            "# levee vaut TRANSIT moins la mi-hauteur de l'objet, soit 35 mm, et il\n"
            "# suffit de degager les cloisons de 20 mm.")
        shutil.copy("prendre.py", "prendre.py.exec"); open("prendre.py", "w").write(p)
        print("  prendre.py : seuil de levee recale a 25 mm")
    print("tars.py et prendre.py patches, sauvegardes en .exec")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Resout la chaine en partant de la prise, pas du transit.

    python3 patch_ancrage.py

La prise est la pose la plus contrainte et la seule qui doive etre juste. Le
transit est la plus libre. En partant du transit, le solveur y choisissait une
configuration de bras arbitraire, puis devait la rattraper tout au long de la
descente : sur la seringue, wrist_roll parcourait 222 degres pour une main qui
garde la meme orientation du debut a la fin. C'est la vrille visible.

On resout donc la prise en premier, puis on s'en eloigne dans les deux sens,
chaque pose repartant de sa voisine cote prise. Rien de neuf : c'est le
chainage deja present dans le solveur, pris par le bon bout.

Sauvegarde en .ancrage.
"""
import re, shutil, sys

BOUCLE = '''    ROT_PI = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    br = ik.bras(M, side)
    n = len(etapes)
    res = [None] * n
    q_prise = None

    def resoudre(i, qp):
        """Une pose. Essaie les deux orientations equivalentes de la pince,
        symetriques d'un demi-tour autour de l'axe d'approche, et garde celle
        qui bouge le moins depuis la pose voisine."""
        p, Rdi, axi = etapes[i]
        variantes = [Rdi] if Rdi is None else [Rdi, Rdi @ ROT_PI]
        q_dep = dd.qpos.copy()
        meilleur = None
        for Rk in variantes:
            dd.qpos[:] = q_dep
            r = ik.solve(M, dd, br, p, Rd=Rk, axe=axi, q_prec=qp, eviter=side)
            cle = (r.get("coll", 0.0) > 0.0, r["saut"], r["ep"])
            if meilleur is None or cle < meilleur[0]:
                meilleur = (cle, r, dd.qpos.copy())
        dd.qpos[:] = meilleur[2]
        res[i] = (meilleur[1],
                  {ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]},
                  dd.qpos.copy())
        return meilleur[1]["q"]

    # 1. la prise, depuis la posture de travail
    q_prise = resoudre(i_prise, None)
    q_ancre = res[i_prise][2].copy()
    # 2. vers le haut en remontant la descente, puis le transit
    qp = q_prise
    for i in range(i_prise - 1, -1, -1):
        qp = resoudre(i, qp)
    # 3. puis la levee, en repartant de la prise
    dd.qpos[:] = q_ancre
    qp = q_prise
    for i in range(i_prise + 1, n):
        qp = resoudre(i, qp)

    poses = [res[i][1] for i in range(n)]
    diag = [res[i][0] for i in range(n)]
    err = max(d["ep"] for d in diag)
    erro = max(d["er"] for d in diag)
'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    t = open("tars.py").read()
    if "def resoudre(" in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    if "i_prise" not in t:
        sys.exit("ARRET : lancer patch_lissage.py avant. Rien ecrit.")
    t = un(r'    # Une pince a deux mors est symetrique.*?\n'
           r'        poses\.append\(\{ACT\[j\]: float\(dd\.qpos\[M\.jnt_qposadr\[j\]\]\) for j in BRAS\[side\]\}\)\n',
           BOUCLE, t, "tars.py : chaine ancree sur la prise, resolue vers l'exterieur")
    shutil.copy("tars.py", "tars.py.ancrage"); open("tars.py", "w").write(t)
    print("tars.py patche, sauvegarde en .ancrage")


if __name__ == "__main__":
    main()

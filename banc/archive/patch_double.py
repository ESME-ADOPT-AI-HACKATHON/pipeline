#!/usr/bin/env python3
"""Resout la chaine dans les deux sens et garde la meilleure.

    python3 patch_double.py

Ancrer sur la prise supprime la vrille du poignet, mesuree : sur la seringue,
wrist_roll passe de 222 a 13 degres parcourus. Mais sur deux cases proches du
corps, gants et aiguille, la branche choisie pour la prise ne se prolonge pas
jusqu'au transit, et l'erreur monte.

On resout donc les deux sens, ancre sur la prise et ancre sur le transit, et
on garde le plan qui a la plus petite erreur, a erreur egale celui qui fait le
moins tourner le bras. Aucune case ne peut reculer par rapport a avant.

Fixe aussi TRANSIT a 0.08 m : mesure de bout en bout, le poignet parcourt
209 degres a 0.20 et 25 a 0.08, pour une garde de 35 mm sous l'objet le plus
haut, soit bien au-dessus des cloisons de 20 mm.

Sauvegarde en .double.
"""
import re, shutil, sys

CHAINE = '''    def chaine(ancre):
        """Resout les n poses. ancre = "prise" part de la pose la plus
        contrainte et s'en eloigne dans les deux sens ; ancre = "transit"
        deroule du premier au dernier point, comme a l'origine."""
        res = [None] * n

        def resoudre(i, qp):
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

        dd.qpos[:] = q_travail
        if ancre == "prise":
            qp = resoudre(i_prise, None)
            ancree = res[i_prise][2].copy()
            for i in range(i_prise - 1, -1, -1):
                qp = resoudre(i, qp)
            dd.qpos[:] = ancree
            qp = res[i_prise][0]["q"]
            for i in range(i_prise + 1, n):
                qp = resoudre(i, qp)
        else:
            qp = None
            for i in range(n):
                qp = resoudre(i, qp)
        dg = [res[i][0] for i in range(n)]
        po = [res[i][1] for i in range(n)]
        Q = np.array([[p[ACT[j]] for j in BRAS[side]] for p in po])
        parcours = float(np.abs(np.diff(Q, axis=0)).sum())
        return (max(d["ep"] for d in dg), parcours, dg, po)

    ROT_PI = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    br = ik.bras(M, side)
    n = len(etapes)
    q_travail = dd.qpos.copy()
    # Deux plans, on garde le meilleur : plus petite erreur d'abord, puis le
    # moins de rotation totale du bras, qui est ce qui se voit a l'ecran.
    plans = [chaine("prise"), chaine("transit")]
    e, parcours, diag, poses = min(plans, key=lambda c: (round(c[0], 4), c[1]))
    err = e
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
    if "def chaine(" in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    if "def resoudre(" not in t:
        sys.exit("ARRET : lancer patch_ancrage.py avant. Rien ecrit.")
    t = un(r'    ROT_PI = np\.array.*?\n    erro = max\(d\["er"\] for d in diag\)\n',
           CHAINE, t, "tars.py : les deux sens calcules, le meilleur retenu")
    t = un(r'    return dict\(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,',
           '    return dict(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,\n'
           '                parcours=parcours,', t, "tars.py : parcours du bras renvoye")
    shutil.copy("tars.py", "tars.py.double"); open("tars.py", "w").write(t)

    c = open("config.py").read()
    c, k = re.subn(r'^TRANSIT = [\d.]+', 'TRANSIT = 0.08', c, flags=re.M)
    if k != 1:
        sys.exit("ARRET : TRANSIT introuvable dans config.py. tars.py a ete ecrit.")
    print("  config.py : TRANSIT = 0.08")
    shutil.copy("config.py", "config.py.double"); open("config.py", "w").write(c)
    print("tars.py et config.py patches, sauvegardes en .double")


if __name__ == "__main__":
    main()

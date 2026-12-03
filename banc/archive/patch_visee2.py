#!/usr/bin/env python3
"""Rend le mode --physique de voir_traj.py regardable, sans toucher a la physique.

    python3 patch_visee2.py

Ce que faisait la premiere version : un v.sync() et un mj_geomDistance par pas
de simulation, par-dessus le sync() que CorpsMujoco.pas fait deja, et le
time.sleep(0.002) du meme pas. Sur les 3840 pas de l'approche, 48 poses a 80
pas, ca donne une approche interminable puis une acceleration brutale quand la
descente, qui ne fait que 540 pas, commence.

Ce que fait cette version : le crochet appelle mj_step lui-meme, donc sans le
sommeil, et ne redessine qu'un pas sur `saut`, 12 par defaut. Des que la
consigne de pince quitte la pre-ouverture, il repasse a tous les pas et remet
le sommeil : la fermeture, qui est le seul moment a examiner, se regarde en
temps reel.

mj_step est appele sur le meme modele et les memes donnees : la trajectoire
simulee est bit a bit la meme qu'avant. Seul le rendu change.

Reglage :  python3 voir_traj.py 5 --physique --saut 30

Sauvegarde dans voir_traj.py.avant_visee2. Refuse d'ecrire si les ancrages
attendus ne sont pas la.
"""
import pathlib
import sys

ICI = pathlib.Path(__file__).resolve().parent
F = ICI / "voir_traj.py"

A1 = """    fige = []
    pas0 = c.pas"""
A1_N = """    fige, cpt = [], [0]
    saut = 12
    if "--saut" in sys.argv:
        saut = max(1, int(sys.argv[sys.argv.index("--saut") + 1]))
    pas0 = c.pas"""

A2 = """    def pas(k=1):
        pas0(k)
        if c.v is None:
            return
        c.v.user_scn.ngeom = 0
        _bille(c.v, cible, BLEU, 0.008)
        _bille(c.v, T.D.site_xpos[T.sid(f"{side}_tcp")], CYAN)
        mil, ecart = entrefer(side)
        _bille(c.v, mil, MAGENTA)
        c.v.sync()
        if not fige and abs(float(T.D.ctrl[a0]) - q_pre) > 1e-6:
            fige.append(1)
            rapport(nom, side, cible, mil, ecart)
            if stop:
                input("  entree pour laisser la pince se fermer...")"""

A2_N = '''    def pas(k=1):
        """Avance la physique et ne dessine qu'un pas sur `saut`, jusqu'a ce
        que la pince commence a se fermer. mj_step est appele directement :
        la simulation est identique, c'est le rendu et le sommeil de
        CorpsMujoco.pas qui sautent."""
        for _ in range(k):
            mujoco.mj_step(T.M, T.D)
            cpt[0] += 1
            serre = abs(float(T.D.ctrl[a0]) - q_pre) > 1e-6
            if c.v is None:
                continue
            if not serre and not fige and cpt[0] % saut:
                continue
            c.v.user_scn.ngeom = 0
            _bille(c.v, cible, BLEU, 0.008)
            _bille(c.v, T.D.site_xpos[T.sid(f"{side}_tcp")], CYAN)
            mil, ecart = entrefer(side)
            _bille(c.v, mil, MAGENTA)
            c.v.sync()
            if serre or fige:
                time.sleep(0.002)
            if not fige and serre:
                fige.append(1)
                rapport(nom, side, cible, mil, ecart)
                if stop:
                    input("  entree pour laisser la pince se fermer...")'''

REMPL = [(A1, A1_N), (A2, A2_N)]


def main():
    if not F.exists():
        sys.exit(f"{F} introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "jouer_physique" not in s:
        sys.exit("patch_visee.py n'a pas ete passe, le commencer par lui")
    if "cpt[0] % saut" in s:
        sys.exit("deja greffe, rien a faire")
    for vieux, _ in REMPL:
        n = s.count(vieux)
        if n != 1:
            sys.exit(f"ancrage trouve {n} fois au lieu d'une :\n{vieux[:70]}")
    for vieux, neuf in REMPL:
        s = s.replace(vieux, neuf, 1)
    (ICI / "voir_traj.py.avant_visee2").write_text(F.read_text())
    F.write_text(s)
    print("rendu allege, sauvegarde dans voir_traj.py.avant_visee2")
    print("essayer :  python3 voir_traj.py 5 --physique")


if __name__ == "__main__":
    main()

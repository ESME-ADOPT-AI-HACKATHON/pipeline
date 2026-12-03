#!/usr/bin/env python3
"""Le planificateur choisit l'orientation de pince au lieu de la subir.

    python3 patch_symetrie.py

Une pince parallele a deux mors a une symetrie d'ordre 2 : ouvrir selon +y ou
selon -y est la MEME prise physique, les deux mors echangent leurs roles.
ik.repere_dessus(-u) vaut exactement repere_dessus(u) tourne de 180 degres
autour de l'axe des doigts. Il existe donc toujours deux orientations cibles
equivalentes pour une prise, et jusqu'ici une seule etait essayee.

Pourquoi ca n'a rien d'anecdotique
-----------------------------------
Les deux pinces du G1-D sont des images MIROIR l'une de l'autre. Mesure sur les
reperes des sites tcp a la keyframe : ecart 0.000 au test miroir contre 0.402
au test d'identite. Or repere_dessus(u) ne depend que de u : la meme matrice
d'orientation est imposee aux deux mains, donc l'une des deux doit se
retourner pour l'atteindre. C'est la vrille du poignet juste avant la descente.

Mesure sur les neuf cases, ecart articulaire entre la fin de l'approche et le
depart de la trajectoire, en degres :

    case                    bras     actuel   retourne    erreur IK
    seringue                droit     168.8      49.5     6.1 -> 0.2 mm
    gaz                     droit     185.0     127.6     9.8 -> 1.7 mm
    pansement_thoracique    droit     108.7      35.2    16.4 -> 0.6 mm
    pince_stylo             droit     105.9      49.3            1.0 mm
    gants                  gauche     138.6     153.3            1.0 mm
    pansement_compressif   gauche      56.9     117.7            0.2 mm
    aiguille_decomp        gauche      45.1     143.3            1.0 mm
    rouleau                gauche      34.2     148.0            1.0 mm
    ciseaux                gauche      30.2     149.3            0.2 mm

Separation parfaite : les quatre cases du bras DROIT veulent l'orientation
retournee, les cinq du GAUCHE veulent l'actuelle. Aucune exception.

En gardant la meilleure des deux par case, les sept cases exploitables passent
toutes sous 57 degres, contre 30 a 185 aujourd'hui. Restent au-dessus gaz et
gants, c'est-a-dire les cases 2 et 3, que la note de reprise ecarte deja pour
proximite du corps.

Ce que ca change aussi
----------------------
pansement_thoracique passait a 16.4 mm d'erreur d'IK, au-dela du SEUIL_IK de
10 mm de prendre.py, donc refuse. Il tombe a 0.6 mm. Et le pire saut interne
de gaz passe de 87 a 5.6 degres.

Enfin, le planificateur CHOISIT desormais son orientation parmi celles qui sont
physiquement equivalentes, au lieu d'en appliquer une ecrite en dur. C'est une
adaptation a l'objet, pas un reglage de banc.

Cout : le temps de planification double, les deux orientations etant resolues.
Environ une seconde par case.

Sauvegardes en .avant_symetrie.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()

ANCIEN_DEF = "def plan_prise(pos, pr, side=None):"
NOUVEAU_DEF = "def _plan_une(pos, pr, side=None):"

NOUVEAU = '''

def plan_prise(pos, pr, side=None, case=None):
    """Planifie une saisie en CHOISISSANT l'orientation de la pince.

    Une pince a deux mors est symetrique d'ordre 2 : l'orientation de prise et
    la meme tournee de 180 degres autour de l'axe des doigts donnent la meme
    prise physique. Les deux sont resolues et la meilleure est gardee.

    C'est necessaire parce que les deux pinces du G1-D sont des images miroir
    l'une de l'autre, alors que repere_dessus() rend la meme matrice pour les
    deux cotes : sans ce choix, un des deux bras doit se retourner le poignet
    juste avant de descendre. Mesure : les quatre cases du bras droit veulent
    l'orientation retournee, les cinq du gauche l'actuelle.

    `case` sert a juger. Avec elle, la vrille est mesuree contre sur_case(), la
    posture reelle d'ou part la trajectoire, ce qui est le bon critere. Sans
    elle on se rabat sur le plus gros ecart interne au plan, qui est correle
    mais moins sur : voir_traj.py, prendre.py et diag_portee.py la passent.
    """
    if pr.get("approche", "lateral") != "dessus":
        return _plan_une(pos, pr, side)
    cands = []
    for tour in (0.0, 180.0):
        p2 = dict(pr)
        p2["angle"] = (float(pr.get("angle", 0.0)) + tour) % 360.0
        pl = _plan_une(pos, p2, side)
        if pl["ok"]:
            pl["retourne"] = bool(tour)
            cands.append(pl)
    if not cands:
        return _plan_une(pos, pr, side)
    qref = sur_case(cands[0]["side"], case) if case is not None else None

    def note(pl):
        Q = np.array([x["q"] for x in pl["diag"]])
        saut = float(np.degrees(np.abs(np.diff(Q, axis=0))).max())
        jonc = (0.0 if qref is None else
                max(abs(np.degrees(pl["poses"][0][a] - qref[a])) for a in qref))
        # Une erreur au-dela du seuil d'exploitation disqualifie d'abord : une
        # trajectoire continue qui rate l'objet de 2 cm ne vaut rien.
        return (pl["err"] > 0.010, jonc + saut + 1e3 * pl["err"])

    return min(cands, key=note)
'''

APPELS = [("prendre.py",
           "    pl = T.plan_prise(pos, asdict(prise))",
           "    pl = T.plan_prise(pos, asdict(prise), case=case)"),
          ("voir_traj.py",
           "            pl = T.plan_prise(pos, asdict(pr))",
           "            pl = T.plan_prise(pos, asdict(pr), case=k)"),
          ("diag_portee.py",
           "    pl = T.plan_prise(pos, asdict(pr))",
           "    pl = T.plan_prise(pos, asdict(pr), case=k)")]


def texte(vieux, neuf, s, quoi):
    if s.count(vieux) != 1:
        sys.exit(f"{quoi} : ancrage trouve {s.count(vieux)} fois au lieu d'une")
    return s.replace(vieux, neuf, 1)


def main():
    t = ICI / "tars.py"
    if not t.exists():
        sys.exit("tars.py introuvable : lancer depuis le dossier mujoco")
    s = t.read_text()
    if "_plan_une" in s:
        sys.exit("deja greffe, rien a faire")
    s = texte(ANCIEN_DEF, NOUVEAU_DEF, s, "renommage de plan_prise")
    s = texte("\n\ndef plan(cible, dzg=None):", NOUVEAU + "\n\ndef plan(cible, dzg=None):",
              s, "insertion du choix d'orientation")
    ecrits = [(t, s)]
    for nom, vieux, neuf in APPELS:
        f = ICI / nom
        if not f.exists():
            print(f"  {nom} absent, saute")
            continue
        ecrits.append((f, texte(vieux, neuf, f.read_text(), f"appel dans {nom}")))
    for f, c in ecrits:
        (f.parent / (f.name + ".avant_symetrie")).write_text(f.read_text())
        f.write_text(c)
    print("greffe. plan_prise essaie les deux orientations et garde la meilleure.")
    print("verifier :  SCENE=scene_medicale.xml python3 voir_traj.py --muet "
          "| grep 'erreur maxi'")


if __name__ == "__main__":
    main()

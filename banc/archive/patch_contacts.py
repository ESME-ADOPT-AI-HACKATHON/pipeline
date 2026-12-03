#!/usr/bin/env python3
"""Affiche ce que touchent le bras et la pince a l'arret sur la fermeture.

    python3 patch_contacts.py

Sur les objets modelises, le TCP (cyan) s'arrete au-dessus du point vise
(bleu) alors que le plan l'atteint a 1 mm pres. C'est donc la physique qui
arrete la descente. Deux suspects : le bout des mors contre le fond ou contre
l'objet, ou le boitier de pince et sa camera contre une cloison avant que les
mors soient en bas.

Apres cette patch, le rapport de voir_traj.py --physique liste a l'instant de
la fermeture chaque contact entre un corps du bras et le reste : corps, geom,
et penetration en mm. Le premier qui touche a une cloison ou au plateau donne
la reponse.

Sauvegarde dans voir_traj.py.avant_contacts.
"""
import pathlib
import sys

ICI = pathlib.Path.cwd()
F = ICI / "voir_traj.py"

A = '''    print("  cyan deja a cote du bleu         -> la physique n'atteint pas "
          "la consigne")'''
A_N = A + '''
    contacts_bras(side)


def contacts_bras(side):
    """Contacts entre un corps du bras ou de la pince et tout le reste."""
    m, d = T.M, T.D
    nb = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "?"
    ng = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}"
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    vus = []
    for c in d.contact[:d.ncon]:
        b1, b2 = nb(m.geom_bodyid[c.geom1]), nb(m.geom_bodyid[c.geom2])
        a1, a2 = any(k in b1 for k in cle), any(k in b2 for k in cle)
        if a1 == a2:
            continue
        g_bras, g_autre = (c.geom1, c.geom2) if a1 else (c.geom2, c.geom1)
        vus.append((nb(m.geom_bodyid[g_bras]), ng(g_bras),
                    nb(m.geom_bodyid[g_autre]), ng(g_autre), -c.dist * 1000))
    if not vus:
        print("  contacts du bras : aucun")
        return
    print("  contacts du bras :")
    for bb, gb, ba, ga, p in sorted(vus, key=lambda x: -x[4]):
        print(f"    {bb:28} {gb:30} -> {ba:16} {ga:22} {p:6.1f} mm")'''


def main():
    if not F.exists():
        sys.exit("voir_traj.py introuvable : lancer depuis le dossier mujoco")
    s = F.read_text()
    if "def contacts_bras" in s:
        sys.exit("deja greffe, rien a faire")
    if s.count(A) != 1:
        sys.exit("ancrage introuvable : patch_visee.py a-t-il ete passe ?")
    (ICI / "voir_traj.py.avant_contacts").write_text(s)
    F.write_text(s.replace(A, A_N, 1))
    print("voir_traj.py greffe, sauvegarde dans voir_traj.py.avant_contacts")


if __name__ == "__main__":
    main()

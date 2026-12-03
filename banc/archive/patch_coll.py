#!/usr/bin/env python3
"""Fait entrer la collision bras / corps dans le choix de l'IK.

    python3 patch_coll.py

Le solveur ne connaissait que les butees articulaires : rien ne l'empechait
de traverser le torse, et c'est ce qu'on voit a l'ecran. Il essaie deja
plusieurs graines et les note ; on ajoute la penetration a la note, et on lui
interdit de s'arreter sur une graine en collision.

Sauvegarde en .coll.
"""
import re, shutil, sys

PEN = '''def penetration(m, d, side, ignorer=("plateau", "ceinture")):
    """Penetration totale, en metres, entre un bras et ce qu'il ne doit pas
    traverser : le tronc, la tete, les jambes, l'autre bras.

    Les corps libres sont ignores, ce sont les objets a saisir. Le plateau et
    la ceinture aussi : leur degagement se mesure a part, avec l'ouverture
    reelle des mors, que la planification ne connait pas encore a cet instant.

    Suppose la cinematique a jour. Appelle mj_collision, pas mj_forward :
    seule la detection de contact est necessaire.
    """
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    mujoco.mj_collision(m, d)
    tot = 0.0
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1, n2 = bn(b1), bn(b2)
        a1 = any(k in n1 for k in cle)
        a2 = any(k in n2 for k in cle)
        if a1 == a2:                      # ni l'un ni l'autre, ou les deux
            continue
        autre = n2 if a1 else n1
        ib = b2 if a1 else b1
        if m.body_jntnum[ib] and m.jnt_type[m.body_jntadr[ib]] == mujoco.mjtJoint.mjJNT_FREE:
            continue                      # objet libre
        if any(k in autre for k in ignorer):
            continue
        tot += max(0.0, -float(c.dist))
    return tot


def corps_touches(m, d, side, ignorer=("plateau", "ceinture")):
    """Noms des corps que le bras traverse, pour le diagnostic."""
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    mujoco.mj_collision(m, d)
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1, n2 = bn(b1), bn(b2)
        a1, a2 = any(k in n1 for k in cle), any(k in n2 for k in cle)
        if a1 == a2:
            continue
        autre, ib = (n2, b2) if a1 else (n1, b1)
        if m.body_jntnum[ib] and m.jnt_type[m.body_jntadr[ib]] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if any(k in autre for k in ignorer):
            continue
        out.add(autre)
    return sorted(out)


'''


def un(motif, neuf, t, etiq, fl=re.S):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=fl)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    s = open("ik.py").read()
    if "def penetration(" in s:
        sys.exit("ARRET : ik.py deja patche. Rien ecrit.")

    s = un(r'def repere\(u\):', PEN + "def repere(u):", s,
           "ik.py : penetration() et corps_touches()")

    s = un(r'          lam0=1e-3, lam_min=1e-6, lam_max=1e2, q_prec=None, saut_max=0\.6,\n'
           r'          w_dev=0\.05, w_prec=0\.60, w_butee=0\.30\):',
           '          lam0=1e-3, lam_min=1e-6, lam_max=1e2, q_prec=None, saut_max=0.6,\n'
           '          w_dev=0.05, w_prec=0.60, w_butee=0.30, eviter=None, w_coll=50.0):',
           s, "ik.solve : parametres eviter et w_coll")

    s = un(r'        pen = float\(np\.sum\(np\.clip\(np\.radians\(3\.0\) - br\.marge\(q\), 0\.0, None\)\)\)\n'
           r'        sc = \(1e3 \* ep \+ 2\.0 \* er \+ w_dev \* br\.dev\(q\) \+ w_butee \* pen\n'
           r'              \+ w_prec \* saut\)\n'
           r'        cands\.append\(\(sc, saut, q\.copy\(\), ep, er, it, ig\)\)\n'
           r'        if ok and saut <= saut_max and \(ig == 0 or sc < 0\.5\):\n'
           r'            break\n',
           '        pen = float(np.sum(np.clip(np.radians(3.0) - br.marge(q), 0.0, None)))\n'
           '        # La penetration dans le tronc pese lourd : une pose qui traverse\n'
           '        # le robot est geometriquement valide mais physiquement fausse, et\n'
           '        # rien dans les butees ne l\'interdit. 50 par metre, soit 0.5 pour\n'
           '        # un centimetre, donc elle domine tous les autres termes.\n'
           '        col = penetration(m, d, eviter) if eviter else 0.0\n'
           '        sc = (1e3 * ep + 2.0 * er + w_dev * br.dev(q) + w_butee * pen\n'
           '              + w_prec * saut + w_coll * col)\n'
           '        cands.append((sc, saut, q.copy(), ep, er, it, ig, col))\n'
           '        if ok and col <= 0.0 and saut <= saut_max and (ig == 0 or sc < 0.5):\n'
           '            break\n',
           s, "ik.solve : penetration dans la note des graines")

    s = un(r'    continus = \[c for c in cands if c\[1\] <= saut_max\]\n'
           r'    sc, saut, q, ep, er, it, ig = min\(continus or cands, key=lambda c: c\[0\]\)\n',
           '    # une pose sans collision prime sur la continuite : un bras qui\n'
           '    # traverse le torse n\'est pas une solution, meme bien enchainee.\n'
           '    libres = [c for c in cands if c[7] <= 0.0]\n'
           '    pool = [c for c in (libres or cands) if c[1] <= saut_max] or (libres or cands)\n'
           '    sc, saut, q, ep, er, it, ig, col = min(pool, key=lambda c: c[0])\n',
           s, "ik.solve : une pose sans collision prime sur la continuite")

    s = un(r'                dev=br\.dev\(q\), saut=saut, continu=bool\(continus\),\n'
           r'                graine=ig, score=sc, q=q\)',
           '                dev=br.dev(q), saut=saut, continu=(saut <= saut_max),\n'
           '                graine=ig, score=sc, q=q, coll=col)',
           s, "ik.solve : collision renvoyee dans le dict")
    shutil.copy("ik.py", "ik.py.coll"); open("ik.py", "w").write(s)

    t = open("tars.py").read()
    if "eviter=side" in t:
        sys.exit("ARRET : tars.py deja patche. Rien ecrit.")
    t = un(r'        r = ik\.solve\(M, dd, br, p, Rd=Rdi, axe=axi, q_prec=qp\)',
           '        r = ik.solve(M, dd, br, p, Rd=Rdi, axe=axi, q_prec=qp, eviter=side)',
           t, "tars.py : plan_prise evite le corps")
    shutil.copy("tars.py", "tars.py.coll"); open("tars.py", "w").write(t)
    print("ik.py et tars.py patches, sauvegardes en .coll")


if __name__ == "__main__":
    main()

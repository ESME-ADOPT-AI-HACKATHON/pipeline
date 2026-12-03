"""Cinematique inverse du bras du G1. Un seul solveur pour les deux bras.

API
---
    bras = ik.Bras(m, "right")                  # construit une fois, mis en cache
    r = ik.solve(m, d, bras, p, Rd)             # 6D : position + orientation
    r = ik.solve(m, d, bras, p)                 # 3D : position seule
    r = ik.solve(m, d, bras, p, axe=(AX_DOIGTS, [0,0,-1]))   # un axe contraint

`solve` modifie d.qpos et renvoie un dict :
    ep        erreur de position finale, en metres
    er        erreur d'orientation finale, en radians
    ok        True si les deux tolerances sont tenues
    iters     iterations consommees
    sat       noms des articulations collees a une butee
    marge     marge minimale a une butee, en radians
    dev       ecart a la posture nominale, en radians, norme ponderee
    graine    index de la graine retenue

solve_ik6 garde la signature de l'ancien solveur et appelle solve, pour que
le code existant tourne sans modification.

Pourquoi ce solveur et pas un amorti simple
-------------------------------------------
Quatre defauts mesures sur l'ancien, tous responsables de la torsion :

1. Les butees etaient appliquees par un clip apres coup. Le jacobien ignorait
   qu'une articulation etait bloquee, donc le solveur continuait de compter sur
   elle, les autres compensaient en se vrillant, et la pose finissait plaquee
   contre les butees. Ici une articulation qui pousse vers sa butee est retiree
   de l'ensemble actif et le pas est recalcule sans elle.
2. La posture de reference etait la pose de depart, pas une posture nominale.
   En chaine, chaque pose prenait la precedente pour reference : la derive
   n'etait jamais rappelee. Ici la reference est la posture de la keyframe.
3. Le poids de posture s'effacait quand l'erreur devenait petite, donc le bras
   gardait la configuration vrillee dans laquelle il avait converge. Ici le
   terme est constant et projete exactement dans l'espace nul, il ne peut donc
   pas degrader la tache.
4. Rien ne departageait les configurations equivalentes. Un bras 7 ddl a un
   cercle de solutions pour une meme pose de main, et le poignet admet deux
   rotations a pi pres. Ici une metrique articulaire penalise les axes de
   vrille, et plusieurs graines sont essayees puis notees.

Le pas utilise mj_kinematics et mj_comPos, pas mj_forward : seule la
cinematique est necessaire au jacobien, c'est environ dix fois plus rapide,
ce qui paye les graines multiples.
"""
import mujoco
import numpy as np

# Axes de la main dans le repere du site TCP, mesures par bootstrap.py.
AX_DOIGTS = np.array([1.0, 0.0, 0.0])   # poignet vers bouts de doigts
AX_POUCE = np.array([0.0, 1.0, 0.0])    # vers le pouce, signe selon le cote
AX_PAUME = np.array([0.0, 0.0, 1.0])    # normale a la paume

# Cout de mouvement par articulation. Plus la valeur est grande, moins le
# solveur se sert de cet axe. Les deux axes de vrille sont penalises : ce sont
# eux qui donnent le bras tordu quand ils sont libres.
COUT = {"shoulder_pitch": 1.0, "shoulder_roll": 1.0, "shoulder_yaw": 2.5,
        "elbow": 1.0, "wrist_roll": 3.0, "wrist_pitch": 1.5, "wrist_yaw": 1.5}


def _nom(m, j):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""


def arm_joints(m, wrist, stop="torso_link"):
    """Articulations rotoides entre le torse et le poignet. Bras uniquement :
    ni jambes ni taille ne bougent, conformement a la posture de travail."""
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, stop)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, wrist)
    js = []
    while b > 0 and b != sid:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                js.append(j)
        b = m.body_parentid[b]
    return sorted(js)


def arm_contacts(m, d, side):
    """Contacts entre un bras et le reste du monde, par paires de corps."""
    keys = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hand")
    bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = bn(m.geom_bodyid[c.geom1]), bn(m.geom_bodyid[c.geom2])
        if any(k in b1 for k in keys) != any(k in b2 for k in keys):
            out.append((b1, b2))
    return out


def penetration(m, d, side, ignorer=("plateau", "ceinture")):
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


def repere(u):
    """Matrice d'orientation de la main : axe des doigts le long de u,
    axe vertical vers le haut. u doit etre horizontal."""
    ax = np.asarray(u, float)
    ax = ax / np.linalg.norm(ax)
    az = np.array([0.0, 0.0, 1.0])
    az = az - np.dot(az, ax) * ax
    az /= np.linalg.norm(az)
    return np.column_stack([ax, np.cross(az, ax), az])


def repere_dessus(u):
    """Orientation pour une prise par le dessus : doigts vers le bas, pouce
    dans le plan horizontal, u donne la direction d'ouverture de la pince."""
    ax = np.array([0.0, 0.0, -1.0])
    ay = np.asarray(u, float)
    ay = ay - np.dot(ay, ax) * ax
    ay /= np.linalg.norm(ay)
    return np.column_stack([ax, ay, np.cross(ax, ay)])


# --------------------------------------------------------------------------
# Description d'un bras, construite une fois par cote
# --------------------------------------------------------------------------

_CACHE = {}


class Bras:
    """Tout ce que le solveur doit savoir d'un bras. Immuable."""

    def __init__(self, m, side, site=None, joints=None, cle_keyframe=0):
        self.side = side
        self.site_nom = site or f"{side}_tcp"
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.site_nom)
        assert self.site >= 0, f"site {self.site_nom} introuvable"
        self.joints = list(joints) if joints is not None \
            else arm_joints(m, f"{side}_wrist_yaw_link")
        self.noms = [_nom(m, j) for j in self.joints]
        self.n = len(self.joints)
        self.dofs = np.array([m.jnt_dofadr[j] for j in self.joints])
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.joints])
        self.lim = m.jnt_limited[self.joints].astype(bool)
        lo = np.array(m.jnt_range[self.joints, 0], float)
        hi = np.array(m.jnt_range[self.joints, 1], float)
        self.lo = np.where(self.lim, lo, -1e3)
        self.hi = np.where(self.lim, hi, 1e3)
        # posture nominale : la keyframe de travail, rentree dans les butees
        qn = np.array([m.key_qpos[cle_keyframe][a] for a in self.qadr], float)
        garde = 0.05 * (self.hi - self.lo)
        self.qnom = np.clip(qn, self.lo + garde, self.hi - garde)
        # largeur de la zone ou la repulsion de butee agit, par articulation
        self.bande = np.minimum(np.radians(10.0), 0.25 * (self.hi - self.lo))
        c = np.array([next((v for k, v in COUT.items() if k in n), 1.0)
                      for n in self.noms], float)
        self.cout = c
        self.sq = np.sqrt(c)          # metrique directe
        self.isq = 1.0 / self.sq      # metrique inverse

    def q(self, d):
        return d.qpos[self.qadr].copy()

    def pose(self, d, q):
        d.qpos[self.qadr] = np.clip(q, self.lo, self.hi)

    def marge(self, q):
        """Distance a la butee la plus proche, par articulation."""
        return np.where(self.lim, np.minimum(q - self.lo, self.hi - q), 1e3)

    def satures(self, q, seuil=np.radians(2.0)):
        return [n for n, mg in zip(self.noms, self.marge(q)) if mg < seuil]

    def dev(self, q):
        return float(np.linalg.norm(self.sq * (q - self.qnom)))


def bras(m, side, **kw):
    """Bras mis en cache, par modele et par cote."""
    k = (id(m), side, kw.get("site"), tuple(kw.get("joints") or ()))
    if k not in _CACHE:
        _CACHE[k] = Bras(m, side, **kw)
    return _CACHE[k]


# --------------------------------------------------------------------------
# Erreurs de tache
# --------------------------------------------------------------------------

def _log_R(Re):
    """Vecteur rotation de Re, en repere monde. Lineaire en l'angle, contrairement
    a la somme des produits vectoriels des colonnes qui sature en sinus."""
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    c = np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-9:
        return 0.5 * v
    s = np.sin(th)
    if s < 1e-9:                      # retournement a pi : direction par la diagonale
        w, V = np.linalg.eigh(Re + np.eye(3))
        return th * V[:, int(np.argmax(w))]
    return (th / (2.0 * s)) * v


def _tache(m, d, br, p, Rd, axe, wori):
    """(erreur empilee, jacobien empile, erreur position, erreur orientation)."""
    R = d.site_xmat[br.site].reshape(3, 3)
    ep = np.asarray(p, float) - d.site_xpos[br.site]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, br.site)
    Jp, Jr = jp[:, br.dofs], jr[:, br.dofs]
    if Rd is not None:
        er = _log_R(Rd @ R.T)
        return (np.concatenate([ep, wori * er]), np.vstack([Jp, wori * Jr]),
                ep, er)
    if axe is not None:
        a_loc, v = axe
        u = np.asarray(v, float)
        u = u / np.linalg.norm(u)
        a = R @ np.asarray(a_loc, float)
        a = a / np.linalg.norm(a)
        cr = np.cross(a, u)
        nc = np.linalg.norm(cr)
        th = float(np.arctan2(nc, np.clip(np.dot(a, u), -1.0, 1.0)))
        er = (th / nc) * cr if nc > 1e-9 else np.zeros(3)
        P = np.eye(3) - np.outer(u, u)     # laisse libre la rotation autour de u
        return (np.concatenate([ep, wori * (P @ er)]),
                np.vstack([Jp, wori * (P @ Jr)]), ep, er)
    return ep, Jp, ep, np.zeros(3)


# --------------------------------------------------------------------------
# Solveur
# --------------------------------------------------------------------------

def _une_passe(m, d, br, p, Rd, axe, wori, kns, iters, tolp, tolr,
               dqmax, lam0, lam_min, lam_max, kbut):
    """Levenberg-Marquardt amorti, ensemble actif sur les butees, posture
    nominale projetee dans l'espace nul. Modifie d.qpos."""
    q = br.q(d)
    lam = lam0
    nt = 6 if (Rd is not None or axe is not None) else 3
    Ieq = np.eye(nt)
    In = np.eye(br.n)
    cout = None
    it = 0
    for it in range(1, iters + 1):
        br.pose(d, q)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        e, J, ep, er = _tache(m, d, br, p, Rd, axe, wori)
        nep, ner = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
        if nep < tolp and ner < tolr:
            break
        c = float(e @ e)
        if cout is not None and c > cout:         # pas refuse : on amortit plus
            q = qprec
            lam = min(lam_max, lam * 4.0)
            if lam >= lam_max:
                break
            continue
        cout, qprec = c, q.copy()
        lam = max(lam_min, lam * 0.6)

        # metrique articulaire : x = sq * q, le solveur travaille en x
        Jx = J * br.isq
        libre = np.ones(br.n, bool)
        for _ in range(br.n + 1):
            Jl = Jx * libre
            dx = Jl.T @ np.linalg.solve(Jl @ Jl.T + lam * Ieq, e)
            # projecteur exact : amorti, il fuirait dans l'espace de tache et le
            # solveur s'equilibrerait entre la cible et la posture de repos.
            N = In - np.linalg.pinv(Jl, rcond=1e-4) @ Jl
            rep = np.where(br.lim,
                           (np.clip(br.bande - (q - br.lo), 0.0, None)
                            - np.clip(br.bande - (br.hi - q), 0.0, None)) / br.bande,
                           0.0)
            dx = dx + N @ (br.sq * (kns * (br.qnom - q) + kbut * rep))
            dx[~libre] = 0.0
            dq = br.isq * dx
            # une articulation deja sur sa butee et qui pousse encore dehors
            # sort de l'ensemble actif : le jacobien ne compte plus sur elle et
            # les autres compensent correctement au lieu de se vriller.
            mauvais = libre & br.lim & (((q >= br.hi - 1e-7) & (dq > 0))
                                        | ((q <= br.lo + 1e-7) & (dq < 0)))
            if not mauvais.any():
                break
            libre &= ~mauvais
            if not libre.any():
                break
        mx = float(np.abs(dq).max())
        if mx > dqmax:
            dq *= dqmax / mx
        q = np.clip(q + dq, br.lo, br.hi)
    br.pose(d, q)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    _, _, ep, er = _tache(m, d, br, p, Rd, axe, wori)
    return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er)), it


def _graines(br, q0, n):
    """Graines essayees dans l'ordre. La premiere est la pose courante, pour
    que les poses resolues en chaine restent continues quand tout va bien."""
    g = [q0.copy(), br.qnom.copy()]
    i_yaw = next((i for i, x in enumerate(br.noms) if "shoulder_yaw" in x), None)
    i_rol = next((i for i, x in enumerate(br.noms) if "wrist_roll" in x), None)
    i_pit = next((i for i, x in enumerate(br.noms) if "shoulder_pitch" in x), None)
    for idx, pas in ((i_yaw, 0.7), (i_rol, np.pi / 2), (i_pit, 0.6)):
        if idx is None:
            continue
        for s in (-1.0, 1.0):
            v = br.qnom.copy()
            v[idx] = np.clip(v[idx] + s * pas, br.lo[idx], br.hi[idx])
            g.append(v)
    rng = np.random.default_rng(12345)       # deterministe : une demo reproductible
    while len(g) < n:
        g.append(rng.uniform(br.lo + 0.1, br.hi - 0.1))
    return g[:max(1, n)]


def solve(m, d, br, p, Rd=None, axe=None, wori=0.5, kns=0.35, kbut=0.6,
          iters=150, tolp=1e-3, tolr=0.02, dqmax=0.25, graines=8,
          lam0=1e-3, lam_min=1e-6, lam_max=1e2, q_prec=None, saut_max=0.6,
          w_dev=0.05, w_prec=0.60, w_butee=0.30, eviter=None, w_coll=50.0):
    """Amene le site du bras sur p. Modifie d.qpos. Voir le module pour le dict
    renvoye.

    Essaie la pose courante d'abord : si elle converge, c'est fini, donc les
    graines ne coutent rien dans le cas normal des poses resolues en chaine.
    Sinon les graines sont essayees puis notees.

    q_prec et saut_max sont le garde-fou de continuite. Une solution qui
    s'ecarte de plus de saut_max radians de la pose precedente est ecartee tant
    qu'une autre tient : c'est elle qui donne le demi-tour du poignet entre deux
    points de passage, le poignet admettant deux rotations a pi pres pour une
    meme orientation de main. Elle n'est retenue que si rien d'autre ne marche.
    """
    q0 = br.q(d)
    cands = []
    for ig, g in enumerate(_graines(br, q0, graines)):
        br.pose(d, g)
        q, ep, er, it = _une_passe(m, d, br, p, Rd, axe, wori, kns, iters,
                                   tolp, tolr, dqmax, lam0, lam_min, lam_max, kbut)
        ok = ep < tolp and er < tolr
        saut = (float(np.abs(q - q_prec).max()) if q_prec is not None else 0.0)
        pen = float(np.sum(np.clip(np.radians(3.0) - br.marge(q), 0.0, None)))
        # La penetration dans le tronc pese lourd : une pose qui traverse
        # le robot est geometriquement valide mais physiquement fausse, et
        # rien dans les butees ne l'interdit. 50 par metre, soit 0.5 pour
        # un centimetre, donc elle domine tous les autres termes.
        col = penetration(m, d, eviter) if eviter else 0.0
        sc = (1e3 * ep + 2.0 * er + w_dev * br.dev(q) + w_butee * pen
              + w_prec * saut + w_coll * col)
        cands.append((sc, saut, q.copy(), ep, er, it, ig, col))
        if ok and col <= 0.0 and saut <= saut_max and (ig == 0 or sc < 0.5):
            break
    # une pose sans collision prime sur la continuite : un bras qui
    # traverse le torse n'est pas une solution, meme bien enchainee.
    libres = [c for c in cands if c[7] <= 0.0]
    pool = [c for c in (libres or cands) if c[1] <= saut_max] or (libres or cands)
    sc, saut, q, ep, er, it, ig, col = min(pool, key=lambda c: c[0])
    br.pose(d, q)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return dict(ep=ep, er=er, ok=(ep < tolp and er < tolr), iters=it,
                sat=br.satures(q), marge=float(br.marge(q).min()),
                dev=br.dev(q), saut=saut, continu=(saut <= saut_max),
                graine=ig, score=sc, q=q, coll=col)


def solve_ik6(m, d, site, p, Rd, joints, iters=150, damp=1e-3, step=0.5,
              tolp=1e-3, tolr=0.02, w=0.5, kns=0.35, band=0.03, **kw):
    """Compatibilite avec l'ancien appel. Renvoie (ep, er, iterations).
    step et band ne servent plus : le pas est borne par dqmax et le poids de
    posture est constant, voir l'en-tete du module."""
    side = "left" if str(site).startswith("left") else "right"
    br = bras(m, side, site=site, joints=tuple(joints))
    r = solve(m, d, br, p, Rd, wori=w, kns=kns, iters=iters, tolp=tolp,
              tolr=tolr, lam0=damp, **kw)
    return r["ep"], r["er"], r["iters"]


def solve_ik3(m, d, site, target, joints, q_rest=None, iters=150, damp=1e-3,
              step=0.6, tol=1e-3, kns=0.5, band=0.03, **kw):
    """Compatibilite : position seule, orientation libre. Renvoie (erreur, iters).
    q_rest est ignore, la reference de posture est celle de la keyframe."""
    side = "left" if str(site).startswith("left") else "right"
    br = bras(m, side, site=site, joints=tuple(joints))
    r = solve(m, d, br, target, None, kns=kns, iters=iters, tolp=tol,
              lam0=damp, **kw)
    return r["ep"], r["iters"]

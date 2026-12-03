"""Planification et execution d'une saisie sur le banc T.A.R.S.-Med.

    python3 tars.py                   les 7 objets, table, sans affichage
    python3 tars.py flacon --vue      un objet, avec le viewer
    python3 tars.py flacon garrot     plusieurs objets, sans affichage

Sequence : T-pose, degagement lateral, pre-approche au-dessus de l'objet,
descente verticale echantillonnee, fermeture, levee echantillonnee.
Les segments verticaux sont echantillonnes en cartesien : interpoler en espace
articulaire donne un chemin courbe et la main percute l'objet par le cote.
"""
import mujoco, mujoco.viewer, numpy as np, ik, mains, pilote_corps, config as C, os, sys, time

# Scene chargee. La variable d'environnement SCENE permet d'ouvrir une autre
# scene sans toucher au code, en particulier scene_medicale.xml, generee par
# objets_medicaux.py avec les objets modelises :
#   SCENE=scene_medicale.xml python3 voir_traj.py 1 --physique
SCENE = os.environ.get("SCENE", "scene_tars.xml")
# HARNAIS=1 ouvre la meme scene avec les deux plaques de sangle du harnais.
# Sans lui, le plateau est simplement soude au torse, ce qui modelise un
# plateau tenu par le bas. Les scenes _harnais sont ecrites par
# make_harnais.py depuis scene/sangles.py du depot thomas ; on s'arrete si
# elles manquent, parce que tourner sans les sangles donnerait un jeu
# faussement positif.
if os.environ.get("HARNAIS", "") not in ("", "0"):
    _sh = SCENE[:-4] + "_harnais.xml" if SCENE.endswith(".xml") else SCENE + "_harnais"
    if not os.path.exists(_sh):
        # Pas sys.exit : ce module est importe par le pipeline, et un exit
        # tuerait le processus hote avec la voix et la vision dedans.
        raise RuntimeError(f"HARNAIS=1 mais {_sh} est absent. "
                           f"Lancer : python3 make_harnais.py")
    SCENE = _sh
M = mujoco.MjModel.from_xml_path(SCENE)
D = mujoco.MjData(M)
njn = lambda j: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
nbn = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i) or ""
bid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, n)
sid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, n)
gid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, n)
ACT = {M.actuator_trnid[a, 0]: a for a in range(M.nu)}
FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
COTES = ("left", "right")


def _g1(c):
    b = bid(c)
    return [g for g in range(M.ngeom) if M.geom_bodyid[g] == b and M.geom_contype[g]][0]


# La main passe par un pilote, voir mains.py : c'est lui qui sait convertir un
# taux de fermeture en consignes et ou la main se referme. Changer de main se
# fait dans config.PILOTE_MAIN, sans toucher a ce fichier.
MAINS = {s: mains.main(M, D, s) for s in COTES}
DOIGTS = {s: MAINS[s].joints for s in COTES}
BOUTS = {s: tuple(MAINS[s].bouts) for s in COTES}
GMAIN = {s: MAINS[s].geoms for s in COTES}
BRAS = {s: ik.arm_joints(M, f"{s}_wrist_yaw_link") for s in COTES}
SITE = {s: M.site_pos[sid(f"{s}_tcp")].copy() for s in COTES}
DIAM = {o["nom"]: o["diam"] for o in C.OBJETS}
DIAM.update({f"canette_{i}": 2 * C.CANETTES["r"] for i in range(1, C.CANETTES["n"] + 1)})

for _s in COTES:
    for _g in GMAIN[_s]:
        M.geom_friction[_g] = C.CONTACT_MAIN["friction"]
        M.geom_condim[_g] = C.CONTACT_MAIN["condim"]

# Trois raccourcis vers le pilote, gardes pour que les outils de mesure
# existants continuent de marcher sans retouche.
def main_a(side, frac):
    """(centre de prise, ouverture, signe du cote pouce) dans le repere du poignet."""
    return MAINS[side].geometrie(frac)


def frac_prise(side, diam):
    """Taux de fermeture auquel l'ouverture de la main egale le diametre."""
    return MAINS[side].serrer_a(diam)


def c_doigts(side, frac):
    """Consignes de doigts pour un taux de fermeture, sans les appliquer."""
    return MAINS[side].consignes(frac)


def c_ouverte(side):
    """T-pose : epaule ouverte vers l'exterieur, bras degage du plateau."""
    o, s = {}, (1.0 if side == "left" else -1.0)
    for j in BRAS[side]:
        q = float(M.key_qpos[0][M.jnt_qposadr[j]])
        if "shoulder_roll" in njn(j):
            lo, hi = M.jnt_range[j]
            q = float(np.clip(q + s * C.PRISE["ouverture_bras"], lo, hi))
        o[ACT[j]] = q
    return o


_CIEL, _SURCASE = {}, {}
AX_BAS = np.array([0.0, 0.0, -1.0])


def _pose_haute(side, xy, depart):
    """Pose du bras avec le TCP a la verticale de xy, a HAUT_APPROCHE au-dessus
    du fond du plateau, doigts vers le bas. La rotation autour de la verticale
    reste libre : elle n'a aucune importance ici et c'est un degre de liberte
    de plus, sans lequel ce point central est hors de portee."""
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    z = min(D.site_xpos[sid(f"comp_{k}")][2] for k in C.CASES) - 0.010
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for a, x in depart.items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[a, 0]]] = x
    mujoco.mj_forward(M, dd)
    r = ik.solve(M, dd, ik.bras(M, side),
                 np.array([xy[0], xy[1], z + C.HAUT_APPROCHE]),
                 axe=(ik.AX_DOIGTS, AX_BAS), eviter=side)
    return {ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]}, r["ep"]


def ciel(side):
    """Posture haute au-dessus des cases que ce bras dessert. Une par cote."""
    if side not in _CIEL:
        mujoco.mj_resetDataKeyframe(M, D, 0)
        mujoco.mj_forward(M, D)
        pts = [D.site_xpos[sid(f"comp_{k}")].copy() for k in C.CASES
               if sid(f"comp_{k}") >= 0
               and (D.site_xpos[sid(f"comp_{k}")][1] > 0) == (side == "left")]
        _CIEL[side] = _pose_haute(side, np.mean(pts, axis=0), c_ouverte(side))[0]
    return _CIEL[side]



TENDRE = getattr(C, "TENDRE", dict(x=0.38, y=0.22, z=0.10, bascule=20.0,
                                   n_haut=12, pas=60, tenue=300))


def chemin_tendu(side, case, Rd, depart):
    """Fin de levee -> au-dessus de la case -> ciel -> presentation.

    Meme strategie que approche(), jouee a l'envers. On repasse par les deux
    postures stables du banc, `sur_case` puis `ciel`, par interpolation
    articulaire pure : chaque articulation va de A vers B de facon monotone,
    donc aucune vrille et aucun passage dans le plateau. Le solveur n'est
    lance qu'une fois le bras degage, depuis le ciel.

    Aller directement de la levee a la pose de presentation faisait 81 deg sur
    une articulation, 307 cumules, et rentrait dans le plateau de 0.3 mm sur
    la case 9.

    Rend (poses, erreur d'IK de la presentation, pire penetration des
    segments articulaires).
    """
    etapes = [depart]
    if case is not None:
        etapes.append(sur_case(side, case))
    etapes.append(ciel(side))
    n = max(2, int(TENDRE.get("n_haut", 12)))
    po, pen = [], 0.0
    for a, b in zip(etapes, etapes[1:]):
        p, q = _droite(side, a, b, n)
        po += p
        pen = max(pen, q)

    # Presentation, resolue depuis le ciel et rejointe en articulaire.
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for act, x in po[-1].items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[act, 0]]] = x
    mujoco.mj_forward(M, dd)
    t = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    Rt, pt = dd.xmat[t].reshape(3, 3), dd.xpos[t].copy()
    s = 1.0 if side == "left" else -1.0
    p1 = pt + Rt @ np.array([TENDRE["x"], s * TENDRE["y"], TENDRE["z"]])
    a = np.radians(TENDRE["bascule"])
    ca, sa = np.cos(a), np.sin(a)
    R = Rd @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    r = ik.solve(M, dd, ik.bras(M, side), p1, Rd=R, axe=None, eviter=side)
    cible = {ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]}
    p, q = _droite(side, po[-1], cible, n)
    return po + p, r["ep"], max(pen, q)


def sur_case(side, case):
    """Posture haute a la verticale d'une case donnee."""
    if (side, case) not in _SURCASE:
        mujoco.mj_resetDataKeyframe(M, D, 0)
        mujoco.mj_forward(M, D)
        p = D.site_xpos[sid(f"comp_{case}")].copy()
        _SURCASE[(side, case)] = _pose_haute(side, p[:2], ciel(side))[0]
    return _SURCASE[(side, case)]


def _contacts_bras(side, q):
    """Penetration maxi entre le bras et TOUT le reste, objets compris."""
    cle = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_dex1")
    bn = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    for a, x in q.items():
        dd.qpos[M.jnt_qposadr[M.actuator_trnid[a, 0]]] = x
    mujoco.mj_kinematics(M, dd)
    mujoco.mj_collision(M, dd)
    p = 0.0
    for c in dd.contact[:dd.ncon]:
        n1, n2 = bn(M.geom_bodyid[c.geom1]), bn(M.geom_bodyid[c.geom2])
        if any(k in n1 for k in cle) != any(k in n2 for k in cle):
            p = max(p, -float(c.dist))
    return p


def _droite(side, a, b, n):
    """Interpolation articulaire pure de a vers b. Aucune IK, donc chaque
    articulation va de A vers B de facon monotone : aucune vrille possible."""
    po, pire = [], 0.0
    for i in range(1, n + 1):
        q = {k: a[k] + (b[k] - a[k]) * (i / n) for k in b}
        pire = max(pire, _contacts_bras(side, q))
        po.append(q)
    return po, pire


def approche(side, case, cible, n=16):
    """Repos -> ciel -> au-dessus de la case -> depart de la trajectoire.

    Renvoie (poses, [penetration de chaque segment]). Une penetration non
    nulle se regarde a l'ecran avant d'etre jouee.
    """
    etapes = [c_ouverte(side), ciel(side), sur_case(side, case), cible]
    po, pen = [], []
    for a, b in zip(etapes, etapes[1:]):
        p, q = _droite(side, a, b, n)
        po += p
        pen.append(q)
    return po, pen


def prise_de_config(cible, dzg=None):
    """Enregistrement de prise d'un objet du banc, reconstitue depuis config.py.
    Pont tant que le dictionnaire de prises n'est pas la seule source."""
    P = C.PRISE
    G = gid(f"{cible}_g")
    demi = float(M.geom_size[G][2] if M.geom_type[G] == mujoco.mjtGeom.mjGEOM_BOX
                 else M.geom_size[G][1])
    return dict(diam=DIAM[cible], demi_h=demi,
                dzg=(getattr(C, "DZG", {}).get(cible, P["dzg"])
                     if dzg is None else dzg),
                marge=getattr(C, "MARGE", {}).get(cible, P["marge"]),
                approche=getattr(C, "APPROCHE", {}).get(cible, "lateral"),
                roulis=0.0, poche=getattr(C, "POCHE", {}).get(cible),
                serrage=getattr(C, "SERRAGE", {}).get(cible, 0.0))


def _plan_une(pos, pr, side=None):
    """Planifie une saisie depuis une position de centre d'objet et un
    enregistrement de prise.

    Ne lit rien sur l'objet lui-meme : tout ce qui le concerne est dans pr.
    C'est ce qui rend le plan valable sur le robot, ou la position vraie de
    l'objet n'existe pas et ou la seule chose connue est la pose du
    compartiment plus la fiche de l'objet.
    """
    P = C.PRISE
    pos = np.asarray(pos, float)
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    side = side or ("left" if pos[1] > 0 else "right")
    fp, etat = frac_prise(side, pr["diam"])
    if fp is None:
        return dict(ok=False, side=side, etat=etat)
    # 0 ou absent = valeur globale PRISE["serrage"]. Ecrit en deux lignes
    # exprès : en une seule, la precedence de `or` donnait ff = fp.
    ser = pr.get("serrage") or P["serrage"]
    ff = min(0.95, fp + ser)
    cp, _, sgy = main_a(side, fp)
    c0, _, _ = main_a(side, 0.0)
    pg = pos + np.array([0.0, 0.0, pr["dzg"]])
    app = pr.get("approche", "lateral")
    if app == "epaule":
        u = pg - D.xpos[bid(f"{side}_shoulder_yaw_link")]
        u[2] = 0.0
    elif app == "dessus":
        # Angle des mors, en degres : 0 = ouverture selon y, 90 = selon x.
        # Il est impose par la CASE et non par l'objet. Les mors ne font que
        # 29 mm d'epaisseur contre (ouverture + 32) mm de large : on les
        # presente en travers, le petit cote de la case prenant l'epaisseur.
        a = np.radians(float(pr.get("angle", 0.0)))
        u = np.array([np.sin(a), np.cos(a), 0.0])
    else:
        u = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
    u /= np.linalg.norm(u)
    # "dessus" : doigts vers le bas, u devient la direction d'ouverture de la
    # pince. Le poignet se place alors au-dessus de l'objet et non 13 cm en
    # arriere, ce qui est la raison pour laquelle la rangee arriere echouait.
    Rd = ik.repere_dessus(u) if app == "dessus" else ik.repere(u)
    ax_transit = np.array([0.0, 0.0, -1.0]) if app == "dessus" else u
    if pr.get("roulis"):
        # roulis de la main autour de son propre axe de doigts : ciseaux a plat
        # et flacon debout ne se prennent pas dans la meme orientation.
        co, si = np.cos(pr["roulis"]), np.sin(pr["roulis"])
        Rd = Rd @ np.array([[1.0, 0.0, 0.0], [0.0, co, -si], [0.0, si, co]])
    s = 1.0 if side == "left" else -1.0
    poche = pr.get("poche")
    if poche is not None:
        pd = pg - Rd @ np.asarray(poche, float)
        pp = pd.copy()
    else:
        pd = pg + Rd @ (SITE[side] - c0
                        + np.array([0.0, sgy * pr["marge"], 0.0]))
        pp = pg + Rd @ (SITE[side] - cp)
    haut = pos[2] + pr["demi_h"]
    NS = int(C.TRAJ["points"])
    if app == "dessus":
        # Transit a hauteur absolue au-dessus du fond du plateau, la meme pour
        # les neuf cases : le bras passe au-dessus de tout le monde, objets
        # compris. Plus de deport lateral, il n'a plus d'objet quand on arrive
        # par le dessus, et la descente reste strictement dans l'axe de la
        # case. Le fond se deduit de l'objet lui-meme, qui y est pose.
        z_t = pos[2] - pr["demi_h"] + C.TRANSIT
        e_lat = np.array([pd[0], pd[1], z_t])
        e_pre = np.array([pd[0], pd[1], min(z_t, haut + P["h_pre"])])
        e_lev = np.array([pp[0], pp[1], z_t])
    else:
        e_lat = np.array([pos[0], pos[1] + s * P["deport"], haut + P["h_survol"]])
        e_pre = np.array([pd[0], pd[1], haut + P["h_pre"]])
        e_lev = pp + np.array([0, 0, P["h_levee"]])
    desc = [e_pre + (pd - e_pre) * (k / NS) for k in range(1, NS + 1)]
    mont = [pp + (e_lev - pp) * (k / NS) for k in range(1, NS + 1)]
    # Contrainte au point de transit, et elle depend de l'approche.
    #
    # "lateral" et "epaule" : le transit est deporte sur le cote de l'objet,
    # c'est une pose franchement differente de la prise. Y imposer
    # l'orientation de prise sur-contraint le bras, qui s'y vrille puis se
    # detord d'un coup au point suivant. On n'y contraint que l'axe des
    # doigts, la rotation autour de cet axe reste libre.
    #
    # "dessus" : e_lat reprend le x et le y de pd, le transit est donc a la
    # verticale exacte du point de prise. La meme orientation y est aussi
    # atteignable qu'a la prise, et la laisser libre est ce qui CREE la
    # vrille : le solveur fixe le roulis au hasard, le point suivant impose
    # l'orientation complete, et le poignet paie l'ecart d'un coup. Mesure sur
    # les neuf cases du G1-D : l'ecart entre transit et pre-descente passe de
    # 49-165 deg a 0, et le pire saut de toute la trajectoire de 49-165 a
    # 1.4-15.5 deg, a precision de position inchangee.
    ctr_transit = ((Rd, None) if app == "dessus"
                   else (None, (ik.AX_DOIGTS, ax_transit)))
    etapes = ([(e_lat,) + ctr_transit, (e_pre, Rd, None)]
              + [(x, Rd, None) for x in desc] + [(pp, Rd, None)]
              + [(x, Rd, None) for x in mont])
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    TP = c_ouverte(side)
    JDE = {ACT[j]: j for j in BRAS[side]}
    for a, x in TP.items():
        dd.qpos[M.jnt_qposadr[JDE[a]]] = x
    mujoco.mj_forward(M, dd)
    br = ik.bras(M, side)
    poses, err, erro, qp, diag = [], 0.0, 0.0, None, []
    for p, Rdi, axi in etapes:
        r = ik.solve(M, dd, br, p, Rd=Rdi, axe=axi, q_prec=qp, eviter=side)
        err, erro, qp = max(err, r["ep"]), max(erro, r["er"]), r["q"]
        diag.append(r)
        poses.append({ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]})
    return dict(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,
                diam=pr["diam"], ouv_pre=pr.get("ouv_pre", 0.0),
                poses=poses, err=err, erro=erro, Rd=Rd, diag=diag,
                etapes=[x[0] for x in etapes])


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


def plan(cible, dzg=None):
    """Compatibilite banc : prise reconstituee depuis config.py et position
    vraie de l'objet lue dans la scene. Le robot passe par plan_prise."""
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    return plan_prise(D.xpos[bid(cible)].copy(), prise_de_config(cible, dzg))


def executer(pl, vue=False, objet=None, corps=None, apres_reset=None):
    """Joue un plan. Renvoie l'etat de la main a l'arrivee.

    `objet` est une mesure de banc uniquement : levee et inclinaison demandent
    de connaitre la pose vraie de l'objet, qui n'existe pas sur le robot. Sans
    lui, le seul verdict est le contact, qui est justement ce que les deux
    mondes savent dire.
    """
    side, TP, po = pl["side"], pl["TP"], pl["poses"]
    B = bid(objet) if objet else -1
    mujoco.mj_resetDataKeyframe(M, D, 0)
    D.ctrl[:] = M.key_ctrl[0]
    # Crochet pose apres la remise a la keyframe : c'est la seule facon de
    # decaler un objet dans sa case sans que le planificateur le sache, voir
    # campagne.py. Le plan est deja fait, il ne peut pas en tenir compte.
    if apres_reset is not None:
        apres_reset(M, D)
    mujoco.mj_forward(M, D)
    z0 = float(D.xpos[B][2]) if B >= 0 else 0.0
    # L'execution passe par un pilote de corps : le banc ecrit dans d.ctrl et
    # fait avancer la physique, le robot publie sur rt/arm_sdk. Les durees sont
    # en pas de simulation des deux cotes, voir pilote_corps.py.
    mien = corps is None
    c = pilote_corps.corps(M, D, vue=vue) if mien else corps
    c.engager()
    rampe = c.rampe
    N = pl["ns"]
    ip = pl.get("i_prise", N + 2)
    # Pince pre-ouverte avant de bouger, sinon les mors frolent le cylindre.
    # ouv_pre : ouverture qui tient dans la case, ecrite par
    # fiches_objets.py. A defaut, diametre + 12 mm comme avant.
    x_pre = MAINS[side].serrer_a(min(0.094, pl.get("ouv_pre")
                                         or pl.get("diam", 0.03) + 0.012))[0]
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

    tous = MAINS[side].contacts()
    pts = sum(1 for _g, quoi in tous if quoi == objet) if objet else len(tous)
    # Releve de fin de levee AVANT la presentation : levee et incl gardent
    # leur sens, qui est la hauteur gagnee au-dessus de la case.
    lev = None
    if B >= 0:
        zb = D.xmat[B].reshape(3, 3)[:, 2]
        lev = (float(D.xpos[B][2] - z0),
               float(np.degrees(np.arccos(np.clip(zb[2], -1.0, 1.0)))))

    # Presentation. Jouee meme pince vide : c'est un mouvement a regarder, et
    # une prise ratee se lit dans pts_tendu, pas dans l'absence de geste.
    tendu = {}
    if TENDRE:
        ch, et, pen = chemin_tendu(side, pl.get("case"), pl["Rd"], po[-1])
        for qt in ch:
            rampe(qt, int(TENDRE.get("pas", 60)), 0)
        rampe(ch[-1], 10, int(TENDRE.get("tenue", 300)))
        t2 = MAINS[side].contacts()
        tendu = dict(err_tendu=et, pen_tendu=pen,
                     pts_tendu=sum(1 for _g, quoi in t2 if quoi == objet))
        if B >= 0:
            zt = D.xmat[B].reshape(3, 3)[:, 2]
            tendu.update(incl_tendu=float(np.degrees(
                np.arccos(np.clip(zt[2], -1.0, 1.0)))))

    if mien:
        c.liberer()
        if hasattr(c, "fermer"):
            c.fermer()
    r = dict(etat="ok", side=side, fp=pl["fp"], ff=pl["ff"], err=pl["err"],
             contact=bool(tous), pts=pts, touche=sorted({c for _g, c in tous}))
    if lev is not None:
        r.update(objet=objet, levee=lev[0], incl=lev[1])
    r.update(tendu)
    return r


def jouer(cible, vue=False, dzg=None):
    """Compatibilite banc : planifie et joue une saisie par nom d'objet."""
    pl = plan(cible, dzg)
    if not pl["ok"]:
        return dict(objet=cible, etat=pl["etat"], side=pl["side"])
    return executer(pl, vue=vue, objet=cible)


if __name__ == "__main__":
    vue = "--vue" in sys.argv
    cibles = [a for a in sys.argv[1:] if not a.startswith("-")] or list(DIAM)
    print(f"{'objet':11}{'bras':7}{'diam':>5}{'f_pri':>7}{'f_fer':>7}{'ik_mm':>7}"
          f"{'levee_mm':>10}{'incl':>7}{'pts':>5}  verdict")
    for c in cibles:
        r = jouer(c, vue=vue)
        if r["etat"] != "ok":
            print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{'-':>7}{'-':>7}{'-':>7}"
                  f"{'-':>10}{'-':>7}{'-':>5}  {r['etat']}")
            continue
        ok = r["levee"] > 0.05 and r["incl"] < 25 and r["pts"] > 0
        print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{r['fp']:7.2f}{r['ff']:7.2f}"
              f"{r['err']*1000:7.1f}{r['levee']*1000:10.1f}{r['incl']:7.1f}{r['pts']:5d}"
              f"  {'OK' if ok else 'echec'}")

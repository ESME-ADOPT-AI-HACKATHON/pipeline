"""Interface main : un seul contrat, un pilote par main montee.

Contrat
-------
    h = mains.main(M, D, "right")        # pilote choisi par config.PILOTE_MAIN

    h.ouverture(x)        applique un taux de fermeture, 0 = ouverte, 1 = fermee
    h.serrer_a(diam)      taux de fermeture pour saisir un diametre, en metres
    h.contact()           True si la main touche quelque chose
    h.contacts()          detail : [(geom de la main, corps touche), ...]
    h.consignes(x)        consignes sans les appliquer, pour une rampe
    h.geometrie(x)        (centre de prise, ouverture, signe du pouce) au poignet
    h.mesure()            ouverture reellement mesuree sur l'etat courant
    h.plage               (ouverture maxi, ouverture mini), en metres

`ouverture` et `contact` sont le minimum que toute main doit savoir faire, donc
le code de decision ne voit que ces deux-la. `geometrie` et `consignes` servent
au planificateur, qui a besoin de savoir ou la main se referme.

Pourquoi un pilote et pas des appels directs
--------------------------------------------
On ne sait pas quelle main sera montee sur le robot. Les trois candidates ne se
pilotent pas du tout pareil : la Dex3-1 est en HandCmd_ sur rt/dex3/{cote}/cmd
avec sept moteurs, la pince parallele est en MotorCmds_ sur rt/hand_sdk avec
quatre moteurs, l'Inspire cinq doigts est en MotorCmds_ sur rt/inspire/cmd avec
les deux mains dans un seul tableau. Du code qui appelle la main en dur se
reecrit sur place. Ici il y a une classe a ajouter, et rien d'autre a toucher.

Le taux de fermeture x est la grandeur commune : chaque pilote le convertit en
consignes a sa facon. `serrer_a` par-dessus permet au dictionnaire de prises de
parler en diametres, qui gardent un sens quand la main change, contrairement a
un taux brut.

Ajouter un pilote
-----------------
Sous-classer `Main`, implementer les six methodes, inscrire la classe dans
PILOTES. Pour une main reelle, seules `consignes`, `ouverture`, `mesure` et
`contact` changent : `_cible` ci-dessous, qui convertit un taux en angle moteur
depuis les butees, se reutilise tel quel.
"""
import mujoco
import numpy as np


def _cible(lo, hi, x):
    """Angle d'une articulation de doigt pour un taux de fermeture x.
    La butee de plus grande amplitude est le cote ou le doigt se referme."""
    return float(x) * (lo if abs(lo) > abs(hi) else hi)


class Main:
    """Contrat. Voir l'en-tete du module."""

    nom = "abstrait"

    def consignes(self, x):
        raise NotImplementedError

    def ouverture(self, x):
        raise NotImplementedError

    def serrer_a(self, diam):
        raise NotImplementedError

    def contact(self):
        raise NotImplementedError

    def contacts(self):
        return []

    def mesure(self):
        raise NotImplementedError

    def geometrie(self, x):
        raise NotImplementedError

    @property
    def plage(self):
        raise NotImplementedError


class Dex3Mujoco(Main):
    """Dex3-1 pilotee par l'API MuJoCo, pour le banc.

    Cinq articulations flechissantes sur les sept de la main participent a la
    prise ; les deux autres sont des abductions qui n'ouvrent ni ne ferment.
    """

    nom = "dex3_mujoco"
    FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    BOUTS = ("hand_thumb_2_link", "hand_index_1_link", "hand_middle_1_link")

    def __init__(self, m, d, side):
        self.m, self.d, self.side = m, d, side
        jn = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        act = {m.actuator_trnid[a, 0]: a for a in range(m.nu)}
        self.joints = [j for j in range(m.njnt) if f"{side}_hand" in jn(j)
                       and any(k in jn(j) for k in self.FLEX)]
        assert self.joints, f"aucune articulation de doigt trouvee pour {side}"
        self.act = [act[j] for j in self.joints]
        self.qadr = [m.jnt_qposadr[j] for j in self.joints]
        self.plages = [tuple(m.jnt_range[j]) for j in self.joints]
        self.poignet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                         f"{side}_wrist_yaw_link")
        self.bouts = [self._geom(f"{side}_{b}") for b in self.BOUTS]
        # geoms de la main et du poignet, cote prise comme cote contact
        self.geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and
                      (f"{side}_hand" in bn(m.geom_bodyid[g])
                       or f"{side}_wrist" in bn(m.geom_bodyid[g]))]
        self._soi = {m.geom_bodyid[g] for g in self.geoms}
        self._cache = {}
        self._nb = bn

    def _geom(self, corps):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, corps)
        assert b >= 0, f"corps {corps} introuvable"
        return [g for g in range(self.m.ngeom)
                if self.m.geom_bodyid[g] == b and self.m.geom_contype[g]][0]

    # ---- commande -------------------------------------------------------

    def consignes(self, x):
        """{identifiant d'actionneur: consigne} sans rien appliquer."""
        return {a: _cible(lo, hi, x) for a, (lo, hi) in zip(self.act, self.plages)}

    def ouverture(self, x):
        for a, v in self.consignes(x).items():
            self.d.ctrl[a] = v

    # ---- geometrie, calibree une fois par taux --------------------------

    def geometrie(self, x):
        """(centre de prise, ouverture en metres, signe du cote pouce) dans le
        repere du poignet. Calcule sur une copie, n'altere pas l'etat courant."""
        k = round(float(x), 3)
        if k not in self._cache:
            dd = mujoco.MjData(self.m)
            mujoco.mj_resetDataKeyframe(self.m, dd, 0)
            for a, (lo, hi) in zip(self.qadr, self.plages):
                dd.qpos[a] = _cible(lo, hi, k)
            mujoco.mj_forward(self.m, dd)
            R = dd.xmat[self.poignet].reshape(3, 3)
            p = dd.xpos[self.poignet]
            loc = lambda g: R.T @ (dd.geom_xpos[g] - p)
            t = loc(self.bouts[0])
            f = (loc(self.bouts[1]) + loc(self.bouts[2])) / 2
            self._cache[k] = ((t + f) / 2, float(np.linalg.norm(t - f)),
                              float(np.sign(t[1] - f[1])))
        return self._cache[k]

    @property
    def plage(self):
        return self.geometrie(0.0)[1], self.geometrie(1.0)[1]

    def serrer_a(self, diam):
        """Taux de fermeture auquel l'ouverture egale diam, en metres.
        Renvoie (taux, "ok"), ou (None, raison) si la main ne peut pas."""
        xs = np.arange(0.0, 1.0001, 0.02)
        ouv = np.array([self.geometrie(x)[1] for x in xs])
        if diam > ouv[0]:
            return None, f"trop gros {diam*1000:.0f}>{ouv[0]*1000:.0f}mm"
        k = np.nonzero(ouv <= diam)[0]
        if len(k) == 0:
            return None, f"trop fin {diam*1000:.0f}<{ouv.min()*1000:.0f}mm"
        return float(xs[k[0]]), "ok"

    # ---- retour d'etat --------------------------------------------------

    def mesure(self):
        """Ouverture reellement atteinte, mesuree sur l'etat courant. C'est ce
        que le pilote DDS lira dans HandState_ au lieu de le recalculer."""
        R = self.d.xmat[self.poignet].reshape(3, 3)
        p = self.d.xpos[self.poignet]
        loc = lambda g: R.T @ (self.d.geom_xpos[g] - p)
        t = loc(self.bouts[0])
        f = (loc(self.bouts[1]) + loc(self.bouts[2])) / 2
        return float(np.linalg.norm(t - f))

    def contacts(self):
        """[(nom du geom de la main, nom du corps touche)]. Les contacts de la
        main avec elle-meme ou avec son propre poignet sont exclus."""
        out = []
        for c in self.d.contact[:self.d.ncon]:
            for g, autre in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self.geoms and self.m.geom_bodyid[autre] not in self._soi:
                    out.append((
                        mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "",
                        self._nb(self.m.geom_bodyid[autre])))
        return out

    def contact(self):
        return bool(self.contacts())


class Dex3Dds(Dex3Mujoco):
    """Dex3-1 reelle, par DDS. Herite toute la geometrie du pilote MuJoCo :
    `serrer_a`, `geometrie` et `plage` restent calcules sur le modele, ce qui
    garantit que le robot reproduit la trajectoire de doigts du banc. Seules
    quatre methodes changent : consignes, ouverture, mesure, contact.

    Butees et encodage du mode repris de l'exemple officiel du SDK,
    example/g1/dex3/g1_dex3_example.cpp. Elles ne sont pas les memes a gauche
    et a droite.
    """

    nom = "dex3_dds"
    N_MOTEUR = 7
    # (maxi, mini) par moteur, exemple officiel
    LIM = {
        "left": ((1.05, 1.05, 1.75, 0.0, 0.0, 0.0, 0.0),
                 (-1.05, -0.724, 0.0, -1.57, -1.75, -1.57, -1.75)),
        "right": ((1.05, 0.742, 0.0, 1.57, 1.75, 1.57, 1.75),
                  (-1.05, -1.05, -1.75, 0.0, 0.0, 0.0, 0.0)),
    }
    # Moteur vers articulation. Les butees identifient les moteurs 0 a 4 sans
    # ambiguite, a 5 milliradians pres. Les moteurs 5 et 6 ont exactement les
    # memes butees que 3 et 4, index et majeur etant identiques : cet ordre est
    # le plus courant mais il reste a confirmer sur le robot, voir verif_dds.py.
    JOINT = ("hand_thumb_0_joint", "hand_thumb_1_joint", "hand_thumb_2_joint",
             "hand_index_0_joint", "hand_index_1_joint",
             "hand_middle_0_joint", "hand_middle_1_joint")

    def __init__(self, m, d, side, iface=None, domaine=0, dt=0.02,
                 kp=1.5, kd=0.1, seuil_pression=200.0, seuil_couple=0.3,
                 init_canal=True):
        super().__init__(m, d, side)
        from unitree_sdk2py.core.channel import (ChannelPublisher,
                                                 ChannelSubscriber,
                                                 ChannelFactoryInitialize)
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
        self.dt, self.kp, self.kd = dt, kp, kd
        self.seuil_pression, self.seuil_couple = seuil_pression, seuil_couple
        self.cmd = unitree_hg_msg_dds__HandCmd_()
        self.etat_main = None
        jn = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        nom_vers_j = {jn(j): j for j in range(m.njnt)}
        act = {m.actuator_trnid[a, 0]: a for a in range(m.nu)}
        # moteur reel vers (actionneur MuJoCo, angle de repos) par le nom
        self.moteur, self.plages_moteur = [], []
        for suff in self.JOINT:
            j = nom_vers_j.get(f"{side}_{suff}")
            assert j is not None, f"{side}_{suff} absent du modele"
            self.moteur.append((act.get(j), float(m.key_qpos[0][m.jnt_qposadr[j]])))
            self.plages_moteur.append((float(m.jnt_range[j][0]),
                                       float(m.jnt_range[j][1])))
        if init_canal:
            if iface:
                ChannelFactoryInitialize(domaine, iface)
            else:
                ChannelFactoryInitialize(domaine)
            self.pub = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
            self.pub.Init()
            self.sub = ChannelSubscriber(f"rt/lf/dex3/{side}/state", HandState_)
            self.sub.Init(self._recu, 10)
        else:
            self.pub = self.sub = None

    def _recu(self, msg):
        self.etat_main = msg

    @staticmethod
    def mode_octet(i, status=0x01, timeout=0x00):
        """mode = id sur 4 bits, status sur 3, timeout sur 1. Exemple officiel."""
        return (i & 0x0F) | ((status & 0x07) << 4) | ((timeout & 0x01) << 7)

    def butees(self, i):
        """Intersection des butees du SDK et de celles du modele. L'exemple
        officiel donne 0.742 au moteur 1 du cote droit la ou le modele donne
        0.724, et 0.724 au moteur 1 du cote gauche : chiffres transposes, tres
        probablement une coquille. On commande donc dans l'intersection, ce qui
        est sur des deux cotes et reproduit exactement la prise du banc."""
        hi, lo = self.LIM[self.side]
        a, b = self.plages_moteur[i]
        return max(lo[i], a), min(hi[i], b)

    def consignes_moteur(self, x):
        """Angles des sept moteurs reels pour un taux de fermeture. Les deux
        moteurs de pouce que le banc ne commande pas gardent leur valeur de
        keyframe, jamais zero.

        Volontairement nommee autrement que `consignes` : celle-ci est indexee
        par moteur reel, `consignes` reste indexee par actionneur MuJoCo comme
        chez tous les pilotes. Les deux jeux d'indices se recouvrent sans se
        correspondre, donc les confondre envoie les doigts sur les jambes.
        """
        bench = super().consignes(x)
        out = {}
        for i, (a, repos) in enumerate(self.moteur):
            lo, hi = self.butees(i)
            out[i] = float(np.clip(_cible(lo, hi, x) if a in bench else repos,
                                   lo, hi))
        return out

    def publier(self, par_moteur, timeout=0x00):
        for i in range(self.N_MOTEUR):
            self.cmd.motor_cmd[i].mode = self.mode_octet(i, timeout=timeout)
            self.cmd.motor_cmd[i].q = float(par_moteur[i])
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].tau = 0.0
            self.cmd.motor_cmd[i].kp = self.kp
            self.cmd.motor_cmd[i].kd = self.kd
        if self.pub:
            self.pub.Write(self.cmd)
        return self.cmd

    def ouverture(self, x):
        self.publier(self.consignes_moteur(x))

    def publier_par_actionneur(self, par_act):
        """Pour le routage depuis le pilote corps : les consignes arrivent en
        identifiants d'actionneur MuJoCo, on les remet sur les sept moteurs et
        on tient les autres a leur valeur de keyframe."""
        v = {}
        for i, (a, repos) in enumerate(self.moteur):
            v[i] = float(par_act[a]) if a in par_act else repos
        return self.publier(v)

    def arreter(self):
        """Coupe en armant le timeout : le seul garde-fou integre de la main."""
        self.publier({i: self._q(i) for i in range(self.N_MOTEUR)}, timeout=0x01)

    def _q(self, i):
        if self.etat_main is None:
            return self.moteur[i][1]
        return float(self.etat_main.motor_state[i].q)

    def etat_moteur_act(self, a):
        """Angle mesure du moteur portant l'actionneur MuJoCo a."""
        for i, (aa, repos) in enumerate(self.moteur):
            if aa == a:
                return self._q(i)
        return 0.0

    def mesure(self):
        """Ouverture reelle : les angles mesures sur la main sont rejoues dans
        le modele, ce qui donne un ecartement en metres et pas en radians."""
        dd = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, dd, 0)
        jn = lambda j: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        nom_vers_j = {jn(j): j for j in range(self.m.njnt)}
        for i, suff in enumerate(self.JOINT):
            j = nom_vers_j[f"{self.side}_{suff}"]
            dd.qpos[self.m.jnt_qposadr[j]] = self._q(i)
        mujoco.mj_forward(self.m, dd)
        R = dd.xmat[self.poignet].reshape(3, 3)
        p = dd.xpos[self.poignet]
        loc = lambda g: R.T @ (dd.geom_xpos[g] - p)
        t = loc(self.bouts[0])
        f = (loc(self.bouts[1]) + loc(self.bouts[2])) / 2
        return float(np.linalg.norm(t - f))

    def contacts(self):
        """[(doigt, cause)]. La main ne sait pas ce qu'elle touche, seulement
        qu'elle touche : la pression si les capteurs repondent, sinon le couple
        estime, qui marche aussi sur une main sans tactile."""
        if self.etat_main is None:
            return []
        out = []
        for i in range(self.N_MOTEUR):
            nom = self.JOINT[i].replace("hand_", "").replace("_joint", "")
            ps = self.etat_main.press_sensor_state
            if i < len(ps) and not getattr(ps[i], "lost", 0):
                pr = np.max(np.abs(np.asarray(ps[i].pressure, float))) \
                    if np.size(ps[i].pressure) else 0.0
                if pr > self.seuil_pression:
                    out.append((nom, "pression"))
                    continue
            if abs(float(self.etat_main.motor_state[i].tau_est)) > self.seuil_couple:
                out.append((nom, "couple"))
        return out

    def contact(self):
        return bool(self.contacts())



class Dex1Mujoco(Main):
    """Pince parallele Dex1-1 pilotee par l'API MuJoCo, pour le banc.

    Deux glissieres opposees, une par mors, couplees par la commande et non
    par une contrainte : on ecrit la meme consigne aux deux actionneurs.

    Le taux de fermeture x reste la grandeur commune du contrat, pour que le
    planificateur n'ait pas a savoir quelle main est montee :

        x = 0   pince grande ouverte, 94.9 mm
        x = 1   pince fermee, 0 mm
        ouverture(x) = OUV_MAX * (1 - x)
        q(x) = (ouverture(x) - OUV_0) / 2, la meme pour les deux mors

    OUV_0 et OUV_MAX sont mesures sur les meshes officiels, pas lus sur la
    fiche catalogue : 45.88 mm a q = 0, 94.88 mm a q = 0.0245, relation
    strictement lineaire.

    Difference de fond avec une main a doigts : le centre de prise ne depend
    pas de x. C'est le site {cote}_tcp, point. geometrie() le renvoie tel
    quel, donc dans plan_prise le terme SITE - c0 et le terme SITE - cp
    s'annulent tous les deux, la pose d'approche et la pose de prise
    deviennent le meme point, et la compensation d'empaumement disparait
    d'elle-meme. Il faut en plus PRISE["marge"] = 0 pour annuler le dernier
    terme, ce que fait patch_mains.py.
    """

    nom = "dex1_mujoco"
    OUV_0 = 0.04588          # ouverture a q = 0, mesuree
    OUV_MAX = 0.09488        # ouverture a q = Q_MAX, mesuree
    Q_MIN, Q_MAX = -0.023, 0.0245
    MORS = ("dex1_finger_link_1", "dex1_finger_link_2")

    def __init__(self, m, d, side):
        self.m, self.d, self.side = m, d, side
        jn = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        act = {m.actuator_trnid[a, 0]: a for a in range(m.nu)}
        self.joints = [j for j in range(m.njnt)
                       if jn(j) in (f"{side}_dex1_finger_joint_1",
                                    f"{side}_dex1_finger_joint_2")]
        assert len(self.joints) == 2, (
            f"attendu 2 glissieres de pince cote {side}, trouve {len(self.joints)}")
        # Un mors peut n'avoir aucun actionneur et suivre l'autre par une
        # contrainte d'egalite, c'est le cas du G1-D : on ne garde que les
        # actionneurs qui existent au lieu de lever un KeyError.
        self.act = [act[j] for j in self.joints if j in act]
        assert self.act, f"aucun actionneur de pince cote {side}"
        self.qadr = [m.jnt_qposadr[j] for j in self.joints]
        self.poignet = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                         f"{side}_wrist_yaw_link")
        self.tcp = m.site_pos[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")].copy()
        self.bouts = [self._geom(f"{side}_{b}") for b in self.MORS]
        self.geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and
                      (f"{side}_dex1" in bn(m.geom_bodyid[g])
                       or f"{side}_wrist" in bn(m.geom_bodyid[g]))]
        self._soi = {m.geom_bodyid[g] for g in self.geoms}
        self._nb = bn

    def _geom(self, corps):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, corps)
        assert b >= 0, f"corps {corps} introuvable"
        return [g for g in range(self.m.ngeom)
                if self.m.geom_bodyid[g] == b and self.m.geom_contype[g]][0]

    # ---- conversions ----------------------------------------------------

    def ouverture_de(self, x):
        """Ouverture en metres pour un taux de fermeture x."""
        return self.OUV_MAX * (1.0 - float(x))

    def q_de(self, x):
        """Consigne d'un mors, bornee a la course reelle."""
        q = (self.ouverture_de(x) - self.OUV_0) / 2.0
        return float(min(self.Q_MAX, max(self.Q_MIN, q)))

    # ---- commande -------------------------------------------------------

    def consignes(self, x):
        q = self.q_de(x)
        return {a: q for a in self.act}

    def ouverture(self, x):
        for a, v in self.consignes(x).items():
            self.d.ctrl[a] = v

    # ---- geometrie ------------------------------------------------------

    def geometrie(self, x):
        """(centre de prise, ouverture, signe du cote pouce) dans le repere du
        poignet. Le centre ne bouge pas avec x : c'est le TCP. Le signe est
        conventionnel, une pince parallele n'a pas de pouce."""
        return self.tcp.copy(), self.ouverture_de(x), 1.0

    @property
    def plage(self):
        return self.OUV_MAX, 0.0

    def serrer_a(self, diam):
        """Taux de fermeture auquel l'ouverture egale diam, en metres.
        (taux, "ok"), ou (None, raison). Une pince parallele n'a pas de
        plancher : le seul refus possible est un objet trop large."""
        if diam > self.OUV_MAX:
            return None, f"trop gros {diam*1000:.0f}>{self.OUV_MAX*1000:.0f}mm"
        if diam <= 0.0:
            return None, "diametre nul ou negatif"
        return float(1.0 - diam / self.OUV_MAX), "ok"

    # ---- retour d'etat --------------------------------------------------

    def mesure(self):
        """Ouverture reellement atteinte. Les deux mors avancent sur des axes
        opposes, donc chacun contribue sa propre course."""
        return float(self.OUV_0 + self.d.qpos[self.qadr[0]] + self.d.qpos[self.qadr[1]])

    def contacts(self):
        out = []
        for c in self.d.contact[:self.d.ncon]:
            for g, autre in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g in self.geoms and self.m.geom_bodyid[autre] not in self._soi:
                    out.append((
                        mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "",
                        self._nb(self.m.geom_bodyid[autre])))
        return out

    def contact(self):
        return bool(self.contacts())


class Dex1dMujoco(Dex1Mujoco):
    """Pince Dex1-1 du modele G1-D de l'equipe, models/g1_dex1.xml.

    Trois differences avec le bloc Dex1 de mujoco_menagerie, toutes mesurees
    par sonde_g1d.py :

      - un seul actionneur par pince, {cote}_gripper, sur finger_joint_1. Le
        mors 2 suit par une contrainte d'egalite jointe, polycoef "0 1 0 0 0"
        et solref "0.005 1".
      - q = 0 est pince FERMEE, pas 45.9 mm d'ouverture. L'ouverture vaut 2q,
        course du joint 0 a 0.041, soit 0 a 81.97 mm.
      - la sur-fermeture passe par le ctrlrange, qui descend a -0.03 sous la
        butee basse du joint. Q_MIN est la borne de COMMANDE et non celle du
        joint : avec 0, toute consigne de serrage serait ecretee et la pince
        ne serrerait jamais.

    Rien d'autre a reecrire : q_de, mesure, serrer_a, plage et geometrie de
    Dex1Mujoco sont deja ecrits en fonction de ces quatre constantes. Avec
    OUV_0 = 0, q_de rend bien ouverture/2.
    """

    nom = "dex1d_mujoco"
    OUV_0 = 0.0              # ouverture a q = 0 : pince fermee
    OUV_MAX = 0.08194        # mesure sur les pads, 81.97 mm
    Q_MIN, Q_MAX = -0.03, 0.041   # bornes de COMMANDE, pas du joint


class Dex1Dds(Dex1Mujoco):
    """Pince Dex1-1 reelle. NON ECRIT, et volontairement.

    La Dex1-1 est en RS-485 a 6 Mbps et non sur rt/dex3 : le canal et le
    format de message sont a lire dans le depot dex1_1_service d'Unitree,
    pas a deviner. Toute la geometrie, serrer_a, geometrie, plage, est
    heritee du pilote MuJoCo, donc le robot reproduira la trajectoire de
    mors du banc. Il reste trois methodes a ecrire : consignes, ouverture,
    mesure, plus contact qui doit passer par le couple ou la pression.
    """

    nom = "dex1_dds"

    def __init__(self, *a, **k):
        raise NotImplementedError(
            "pilote Dex1-1 reel non ecrit : lire dex1_1_service (RS-485) avant")


PILOTES = {Dex3Mujoco.nom: Dex3Mujoco, Dex3Dds.nom: Dex3Dds,
           Dex1Mujoco.nom: Dex1Mujoco, Dex1Dds.nom: Dex1Dds,
           Dex1dMujoco.nom: Dex1dMujoco}


def main(m, d, side, pilote=None):
    """Main du cote demande, pilote choisi par config.PILOTE_MAIN."""
    if pilote is None:
        try:
            import config
            pilote = getattr(config, "PILOTE_MAIN", Dex3Mujoco.nom)
        except ImportError:
            pilote = Dex3Mujoco.nom
    assert pilote in PILOTES, f"pilote {pilote} inconnu, connus : {list(PILOTES)}"
    return PILOTES[pilote](m, d, side)


if __name__ == "__main__":
    m = mujoco.MjModel.from_xml_path("scene_tars.xml")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    for side in ("left", "right"):
        h = main(m, d, side)
        omax, omin = h.plage
        print(f"{side:6} pilote {h.nom:14} {len(h.joints)} articulations, "
              f"ouverture {omax*1000:.1f} a {omin*1000:.1f} mm")
        print(f"       mesure a l'etat courant {h.mesure()*1000:.1f} mm, "
              f"contact {h.contact()}")
        for diam in (0.015, 0.025, 0.036, 0.060, 0.095):
            x, etat = h.serrer_a(diam)
            r = f"x = {x:.2f}" if x is not None else etat
            print(f"       serrer_a({diam*1000:.0f} mm) -> {r}")

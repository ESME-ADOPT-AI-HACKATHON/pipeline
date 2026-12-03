"""Pilote du haut du corps : meme contrat pour le banc et pour le robot.

Contrat
-------
    c = pilote_corps.corps(M, D)        # pilote choisi par config.PILOTE_CORPS

    c.engager()                 prend la main sur les bras. Rien a faire en simu.
    c.rampe(cibles, n, tenue)   va vers des consignes, en n pas puis tenue pas
    c.etat()                    {identifiant d'actionneur: angle mesure}
    c.liberer()                 rend la main au controleur du robot
    c.pas(k)                    avance de k pas (simu) ou attend l'equivalent

`cibles` est un dict {identifiant d'actionneur MuJoCo: angle}, exactement ce que
produit le planificateur. C'est le pilote qui traduit vers les indices moteur du
robot, par les noms d'articulation.

`n` et `tenue` sont en pas de simulation. Le pilote robot les convertit en
secondes avec le pas de temps du modele, donc les memes nombres donnent la meme
duree des deux cotes et le code d'execution n'a pas a savoir ou il tourne.

Pourquoi rt/arm_sdk et pas rt/lowcmd
------------------------------------
rt/lowcmd prend les 29 articulations et court-circuite le controleur
d'equilibre : sur un robot debout, ou en squat, il tombe. Il exige en plus le
mode debug, L2 + A, sans quoi le controleur interne et le SDK se battent et le
robot tremble.

rt/arm_sdk est l'interface du haut du corps fournie par le service de mouvement.
Elle ne demande pas le mode debug et cohabite avec le controleur interne par un
poids de melange :

    commande executee = commande du controleur x (1 - poids)
                      + commande utilisateur  x poids

Le poids s'ecrit dans le champ q de l'articulation 29, qui n'existe pas. Il se
monte progressivement de 0 a 1 en tenant la pose mesuree, sinon le bras part au
debattement des le premier message.

Point qui casse une demo : arm_sdk couvre les bras ET la taille. Toute
articulation couverte par le canal et absente des consignes recoit donc sa
position mesuree, pas un zero.

Indices moteur
--------------
Repris de l'exemple officiel du SDK, example/g1/high_level/g1_arm7_sdk_dds_example.py,
pas de memoire. A verifier quand meme sur le robot avec verif_dds.py : le modele
monte peut differer, et les indices 13, 14, 20, 21, 27 et 28 ne sont pas valides
sur toutes les variantes.
"""
import time

import mujoco
import numpy as np

# Articulation MuJoCo vers indice moteur du G1, 29 moteurs plus le poids.
G1_INDEX = {
    "waist_yaw_joint": 12,
    "waist_roll_joint": 13,          # invalide si la taille est bloquee
    "waist_pitch_joint": 14,         # invalide si la taille est bloquee
    "left_shoulder_pitch_joint": 15,
    "left_shoulder_roll_joint": 16,
    "left_shoulder_yaw_joint": 17,
    "left_elbow_joint": 18,
    "left_wrist_roll_joint": 19,
    "left_wrist_pitch_joint": 20,    # invalide sur le G1 23 ddl
    "left_wrist_yaw_joint": 21,      # invalide sur le G1 23 ddl
    "right_shoulder_pitch_joint": 22,
    "right_shoulder_roll_joint": 23,
    "right_shoulder_yaw_joint": 24,
    "right_elbow_joint": 25,
    "right_wrist_roll_joint": 26,
    "right_wrist_pitch_joint": 27,   # invalide sur le G1 23 ddl
    "right_wrist_yaw_joint": 28,     # invalide sur le G1 23 ddl
}
I_POIDS = 29
TOPIC_CMD = "rt/arm_sdk"
TOPIC_ETAT = "rt/lowstate"


class Corps:
    """Contrat. Voir l'en-tete du module."""

    nom = "abstrait"

    def engager(self, duree=2.0):
        pass

    def liberer(self, duree=1.0):
        pass

    def pas(self, k=1):
        raise NotImplementedError

    def rampe(self, cibles, n, tenue=0):
        raise NotImplementedError

    def etat(self):
        raise NotImplementedError


class CorpsMujoco(Corps):
    """Le banc. Ecrit dans d.ctrl et fait avancer la physique. Extraction a
    l'identique de ce que faisait tars.executer, viewer compris."""

    nom = "mujoco"

    def __init__(self, m, d, vue=False):
        self.m, self.d = m, d
        self.v = mujoco.viewer.launch_passive(m, d) if vue else None
        self.act_de_joint = {m.actuator_trnid[a, 0]: a for a in range(m.nu)}

    def pas(self, k=1):
        for _ in range(k):
            mujoco.mj_step(self.m, self.d)
            if self.v:
                self.v.sync()
                time.sleep(0.002)

    def rampe(self, cibles, n, tenue=0):
        s0, t0 = self.d.ctrl.copy(), self.d.ctrl.copy()
        for a, x in cibles.items():
            t0[a] = x
        for i in range(n + tenue):
            self.d.ctrl[:] = s0 + (t0 - s0) * min(1.0, (i + 1) / n)
            self.pas()

    def etat(self):
        qadr = {a: self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]]
                for a in range(self.m.nu)}
        return {a: float(self.d.qpos[k]) for a, k in qadr.items()}

    def fermer(self):
        if self.v:
            self.v.close()
            self.v = None


class CorpsArmSdk(Corps):
    """Le robot, par rt/arm_sdk. Non teste sur robot : verif_dds.py controle la
    plomberie, les indices et le CRC sans robot, le poids se verifie bras en
    l'air en vingt secondes."""

    nom = "arm_sdk"

    def __init__(self, m, d=None, iface=None, domaine=0, dt=0.02,
                 kp=60.0, kd=1.5, taille=True, init_canal=True):
        from unitree_sdk2py.core.channel import (ChannelPublisher,
                                                 ChannelSubscriber,
                                                 ChannelFactoryInitialize)
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.m, self.dt, self.kp, self.kd = m, dt, kp, kd
        self.crc = CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.etat_bas = None
        jn = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        # actionneur MuJoCo vers indice moteur robot, par le nom d'articulation
        self.idx = {}
        for a in range(m.nu):
            nom = jn(m.actuator_trnid[a, 0])
            if nom in G1_INDEX:
                self.idx[a] = G1_INDEX[nom]
        assert self.idx, "aucune articulation du haut du corps reconnue"
        # articulations du canal a tenir meme quand on ne les commande pas
        self.tenus = sorted(set(self.idx.values()))
        if not taille:
            self.tenus = [i for i in self.tenus if i >= 15]
        self.poids = 0.0
        # Mains enregistrees : sur le robot les doigts ne passent pas par le
        # meme topic que les bras, c'est ici qu'on repartit. Le code
        # d'execution continue d'envoyer un seul dictionnaire de consignes.
        self.mains = []
        if init_canal:
            if iface:
                ChannelFactoryInitialize(domaine, iface)
            else:
                ChannelFactoryInitialize(domaine)
            self.pub = ChannelPublisher(TOPIC_CMD, LowCmd_)
            self.pub.Init()
            self.sub = ChannelSubscriber(TOPIC_ETAT, LowState_)
            self.sub.Init(self._recu, 10)
        else:
            self.pub = self.sub = None

    def _recu(self, msg):
        self.etat_bas = msg

    def _q_mesure(self, i):
        if self.etat_bas is None:
            return 0.0
        return float(self.etat_bas.motor_state[i].q)

    def _ecrire(self, q_par_indice):
        """Un message : poids, puis toutes les articulations tenues."""
        self.cmd.motor_cmd[I_POIDS].q = float(self.poids)
        for i in self.tenus:
            self.cmd.motor_cmd[i].q = float(q_par_indice.get(i, self._q_mesure(i)))
            self.cmd.motor_cmd[i].dq = 0.0
            self.cmd.motor_cmd[i].tau = 0.0
            self.cmd.motor_cmd[i].kp = self.kp
            self.cmd.motor_cmd[i].kd = self.kd
        self.cmd.crc = self.crc.Crc(self.cmd)
        if self.pub:
            self.pub.Write(self.cmd)
        return self.cmd

    def attendre_etat(self, delai=5.0):
        t0 = time.time()
        while self.etat_bas is None and time.time() - t0 < delai:
            time.sleep(0.05)
        assert self.etat_bas is not None, (
            f"aucun {TOPIC_ETAT} recu en {delai:.0f} s : interface reseau ou "
            f"domaine DDS faux, ou robot eteint")

    def engager(self, duree=2.0):
        """Attend un etat frais, puis monte le poids de 0 a 1 en tenant la pose
        mesuree. Rien ne bouge pendant cette montee, c'est voulu."""
        self.attendre_etat()
        n = max(1, int(duree / self.dt))
        for i in range(n):
            self.poids = (i + 1) / n
            self._ecrire({})
            time.sleep(self.dt)

    def liberer(self, duree=1.0):
        """Redescend le poids a 0 : le controleur du robot reprend les bras."""
        n = max(1, int(duree / self.dt))
        q = {i: self._q_mesure(i) for i in self.tenus}
        for i in range(n):
            self.poids = 1.0 - (i + 1) / n
            self._ecrire(q)
            time.sleep(self.dt)
        self.poids = 0.0

    def pas(self, k=1):
        time.sleep(k * float(self.m.opt.timestep))

    def ajouter_main(self, main):
        """Enregistre un pilote de main pour que les consignes de doigts soient
        routees vers son topic. La main doit exposer .act et
        .publier_par_actionneur."""
        self.mains.append(main)

    def _router(self, cibles):
        """Separe les consignes de bras des consignes de doigts."""
        bras = {self.idx[a]: x for a, x in cibles.items() if a in self.idx}
        doigts = []
        for h in self.mains:
            part = {a: x for a, x in cibles.items() if a in h.act}
            if part:
                doigts.append((h, part))
        return bras, doigts

    def rampe(self, cibles, n, tenue=0):
        """Interpole en n pas de simulation convertis en secondes, puis tient.
        Les doigts partent sur leur propre topic, les bras sur arm_sdk."""
        duree = max(self.dt, n * float(self.m.opt.timestep))
        tenue_s = tenue * float(self.m.opt.timestep)
        but, doigts = self._router(cibles)
        depart = {i: self._q_mesure(i) for i in but}
        dep_d = [(h, {a: h.etat_moteur_act(a) for a in p}) for h, p in doigts]
        nb = max(1, int(duree / self.dt))
        for k in range(nb):
            r = (k + 1) / nb
            self._ecrire({i: (1.0 - r) * depart[i] + r * but[i] for i in but})
            for (h, p), (_, d0) in zip(doigts, dep_d):
                h.publier_par_actionneur(
                    {a: (1.0 - r) * d0[a] + r * x for a, x in p.items()})
            time.sleep(self.dt)
        t0 = time.time()
        while time.time() - t0 < tenue_s:
            self._ecrire(but)
            for h, p in doigts:
                h.publier_par_actionneur(p)
            time.sleep(self.dt)

    def etat(self):
        return {a: self._q_mesure(i) for a, i in self.idx.items()}


PILOTES = {CorpsMujoco.nom: CorpsMujoco, CorpsArmSdk.nom: CorpsArmSdk}


def corps(m, d=None, pilote=None, **kw):
    if pilote is None:
        try:
            import config
            pilote = getattr(config, "PILOTE_CORPS", CorpsMujoco.nom)
        except ImportError:
            pilote = CorpsMujoco.nom
    assert pilote in PILOTES, f"pilote {pilote} inconnu, connus : {list(PILOTES)}"
    return PILOTES[pilote](m, d, **kw)

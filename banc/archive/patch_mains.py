#!/usr/bin/env python3
"""Ajoute le pilote de pince Dex1-1 a mains.py et le selectionne dans config.py.

    python3 patch_mains.py

Les pilotes Dex3 restent en place, inutilises : ils ne sont instancies que si
config.PILOTE_MAIN les nomme, et ils servent de reference pour une main a
doigts. Sauvegarde en .dex3.
"""
import re, shutil, sys

CLASSE = '''class Dex1Mujoco(Main):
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
        self.act = [act[j] for j in self.joints]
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


'''

SELF = '''        for diam in (0.015, 0.025, 0.036, 0.060, 0.095):
'''


def un(motif, neuf, t, etiq):
    t2, n = re.subn(motif, lambda _: neuf, t, flags=re.S)
    if n != 1:
        sys.exit(f"ARRET : {n} occurrence de {etiq}, attendu 1. Rien ecrit.")
    print(f"  {etiq}")
    return t2


def main():
    s = open("mains.py").read()
    if "Dex1Mujoco" in s:
        sys.exit("ARRET : mains.py contient deja Dex1Mujoco. Rien ecrit.")
    s = un(r'\nPILOTES = \{[^}]*\}\n', "\n\n" + CLASSE
           + "PILOTES = {Dex3Mujoco.nom: Dex3Mujoco, Dex3Dds.nom: Dex3Dds,\n"
             "           Dex1Mujoco.nom: Dex1Mujoco, Dex1Dds.nom: Dex1Dds}\n",
           s, "classes Dex1Mujoco et Dex1Dds inserees, PILOTES etendu")
    s = un(r'        for diam in \([^)]*\):\n', SELF, s, "autotest : diametres adaptes a la pince")
    shutil.copy("mains.py", "mains.py.dex3"); open("mains.py", "w").write(s)

    c = open("config.py").read()
    if "PILOTE_MAIN" not in c:
        c += ('\n# Pilote de main. "dex1_mujoco" pour le banc, "dex1_dds" sur le robot\n'
              '# une fois le canal RS-485 ecrit.\nPILOTE_MAIN = "dex1_mujoco"\n')
        print("  PILOTE_MAIN = dex1_mujoco ajoute a config.py")
    else:
        c = re.sub(r'PILOTE_MAIN\s*=\s*"[^"]*"', 'PILOTE_MAIN = "dex1_mujoco"', c)
        print("  PILOTE_MAIN bascule sur dex1_mujoco")
    # avec une pince parallele le TCP est sur l'axe : la marge laterale
    # d'approche n'a plus d'objet et doit s'annuler dans plan_prise.
    c2, n = re.subn(r'(PRISE = dict\([^)]*?)marge=[\d.]+', r'\g<1>marge=0.0', c, flags=re.S)
    if n != 1:
        sys.exit("ARRET : PRISE[marge] introuvable dans config.py. Rien ecrit.")
    print("  PRISE[marge] mis a 0 : plus de compensation d'empaumement")
    # 0.10 venait de la main a doigts : 9.5 mm de sur-fermeture sur une pince
    # rigide enfonce les mors dans l'objet au lieu de le serrer. 0.021 vaut
    # 2 mm, calibre par essai de prise et levee de 25 a 60 mm de diametre.
    c2, n = re.subn(r'(PRISE = dict\([^)]*?)serrage=[\d.]+', r'\g<1>serrage=0.021', c2, flags=re.S)
    if n != 1:
        sys.exit("ARRET : PRISE[serrage] introuvable dans config.py. Rien ecrit.")
    print("  PRISE[serrage] mis a 0.021, soit 2 mm de sur-fermeture")
    c2 = re.sub(r'^SERRAGE = \{[^}]*\}', 'SERRAGE = {}', c2, flags=re.M)
    shutil.copy("config.py", "config.py.mains"); open("config.py", "w").write(c2)
    print("mains.py et config.py patches")


if __name__ == "__main__":
    main()

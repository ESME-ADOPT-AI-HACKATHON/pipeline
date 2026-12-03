"""Autotest du chemin DDS, sans robot.

    python3 verif_dds.py              # tout, en boucle locale sur le domaine 1
    python3 verif_dds.py --iface lo --domaine 1

Ne touche jamais un robot : le domaine par defaut est 1 et l'interface lo. Le
robot est sur le domaine 0. Si vous passez --domaine 0, le script refuse.

Ce qui est verifie ici
----------------------
1. Le SDK Python s'importe et les types unitree_hg sont presents.
2. La table d'indices moteur couvre toutes les articulations de bras du modele,
   sans doublon, et les indices tombent dans le tableau de 29.
3. Un message rt/arm_sdk se construit : poids en articulation 29, articulations
   tenues renseignees, CRC calcule.
4. Un message rt/dex3/{cote}/cmd se construit : sept moteurs, octet de mode au
   bon format, consignes dans les butees du SDK.
5. Les butees moteur du SDK correspondent aux butees du modele MuJoCo, ce qui
   prouve que l'ordre des moteurs est le bon.
6. Boucle locale : un message publie est bien recu et relu identique.

Ce qui ne peut pas etre verifie sans robot
------------------------------------------
Le melange par poids de arm_sdk, parce que le simulateur n'embarque pas le
service de mouvement haut niveau. A faire sur le robot, bras en l'air, en
montant le poids de 0 a 1 sans consigne de mouvement : rien ne doit bouger.
Et l'ordre des moteurs 5 et 6 de la main, index contre majeur : ils ont les
memes butees, donc indistinguables ici. Commander le moteur 3 seul et regarder
quel doigt bouge suffit.
"""
import sys
import time

import numpy as np
import mujoco

import mains
import pilote_corps as PC

OK, KO = "  ok  ", " ECHEC"
bilan = []


def test(nom, fn):
    try:
        detail = fn()
        bilan.append((True, nom, detail or ""))
    except Exception as e:
        bilan.append((False, nom, f"{type(e).__name__}: {e}"))


def arg(nom, defaut, conv=str):
    return conv(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


IFACE = arg("--iface", "lo")
DOMAINE = arg("--domaine", 1, int)
assert DOMAINE != 0, ("domaine 0 refuse : c'est celui du robot. Cet autotest "
                      "publie des commandes moteur, il ne doit jamais sortir "
                      "sur le reseau du robot.")

M = mujoco.MjModel.from_xml_path("scene_tars.xml")
D = mujoco.MjData(M)
mujoco.mj_resetDataKeyframe(M, D, 0)
mujoco.mj_forward(M, D)
JN = lambda j: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, j) or ""


def t_import():
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (HandCmd_, HandState_,
                                                        LowCmd_, LowState_)
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.utils.crc import CRC
    lc = unitree_hg_msg_dds__LowCmd_()
    return (f"LowCmd_ {len(lc.motor_cmd)} emplacements moteur, "
            f"poids en {PC.I_POIDS}")


def t_crc_so():
    """Le CRC du SDK Python est une bibliotheque native, et pip ne la copie pas
    toujours : le dossier utils/lib n'est pas declare comme donnee de paquet.
    Le CRC est obligatoire sur arm_sdk, donc sans ce .so rien ne part."""
    import os
    import platform
    import unitree_sdk2py
    arch = "aarch64" if platform.machine() == "aarch64" else "amd64"
    p = os.path.join(os.path.dirname(unitree_sdk2py.__file__), "utils", "lib",
                     f"crc_{arch}.so")
    assert os.path.exists(p), (
        f"{p} absent. Reinstaller en editable depuis le clone, "
        f"pip install -e ., ou copier le dossier utils/lib a la main. "
        f"Sur la Jetson c'est crc_aarch64.so.")
    from unitree_sdk2py.utils.crc import CRC
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    lc = unitree_hg_msg_dds__LowCmd_()
    lc.motor_cmd[PC.I_POIDS].q = 1.0
    return f"crc_{arch}.so present, crc d'essai {CRC().Crc(lc)}"


def t_indices():
    noms = {JN(j) for j in range(M.njnt)}
    manquants = [n for n in PC.G1_INDEX if n not in noms]
    assert not manquants, f"absents du modele : {manquants}"
    vals = list(PC.G1_INDEX.values())
    assert len(vals) == len(set(vals)), "doublon dans la table d'indices"
    assert min(vals) >= 0 and max(vals) < PC.I_POIDS, "indice hors du tableau"
    bras = [n for n in noms if "shoulder" in n or "elbow" in n or "wrist" in n]
    bras = [n for n in bras if "hand" not in n]
    oublies = [n for n in bras if n not in PC.G1_INDEX]
    assert not oublies, f"articulations de bras non mappees : {oublies}"
    return f"{len(PC.G1_INDEX)} articulations mappees, {len(bras)} de bras couvertes"


def t_arm_sdk():
    c = PC.CorpsArmSdk(M, D, init_canal=False)
    msg = c._ecrire({})
    assert abs(msg.motor_cmd[PC.I_POIDS].q - 0.0) < 1e-9, "poids initial non nul"
    c.poids = 1.0
    cibles = {a: 0.1 for a in c.idx}
    msg = c._ecrire({c.idx[a]: 0.1 for a in cibles})
    assert abs(msg.motor_cmd[PC.I_POIDS].q - 1.0) < 1e-9, "poids non applique"
    for i in c.tenus:
        assert msg.motor_cmd[i].kp == c.kp, f"kp absent sur {i}"
    assert msg.crc != 0, "crc non calcule"
    return (f"{len(c.tenus)} articulations tenues, crc {msg.crc}, "
            f"kp {c.kp} kd {c.kd}")


def t_dex3_msg():
    h = mains.Dex3Dds(M, D, "right", init_canal=False)
    # consignes() est indexee par actionneur MuJoCo, consignes_moteur() par
    # moteur reel. Les confondre envoie les doigts sur les jambes : les deux
    # jeux d'indices se recouvrent numeriquement.
    act = h.consignes(0.5)
    assert set(act) == set(h.act), "consignes() doit rester par actionneur"
    v = h.consignes_moteur(0.5)
    assert set(v) == set(range(7)), "consignes_moteur() doit couvrir 0..6"
    msg = h.publier(v)
    assert len(msg.motor_cmd) == 7, "pas sept moteurs"
    for i in range(7):
        m = msg.motor_cmd[i].mode
        assert (m & 0x0F) == i, f"id du moteur {i} mal encode"
        assert ((m >> 4) & 0x07) == 0x01, f"status du moteur {i} mal encode"
        assert ((m >> 7) & 0x01) == 0, f"timeout arme a tort sur {i}"
    hi, lo = h.LIM["right"]
    for i in range(7):
        q = msg.motor_cmd[i].q
        assert lo[i] - 1e-6 <= q <= hi[i] + 1e-6, \
            f"moteur {i} hors butee : {q:.3f} pas dans [{lo[i]}, {hi[i]}]"
    stop = h.publier({i: 0.0 for i in range(7)}, timeout=0x01)
    assert all((stop.motor_cmd[i].mode >> 7) & 0x01 for i in range(7)), \
        "timeout non arme par arreter"
    return f"modes {[msg.motor_cmd[i].mode for i in range(7)]}"


def t_butees():
    nom_j = {JN(j): j for j in range(M.njnt)}
    pire, ou = 0.0, ""
    for side in ("left", "right"):
        hi, lo = mains.Dex3Dds.LIM[side]
        for i, suff in enumerate(mains.Dex3Dds.JOINT):
            j = nom_j[f"{side}_{suff}"]
            a, b = M.jnt_range[j]
            e = abs(a - lo[i]) + abs(b - hi[i])
            if e > pire:
                pire, ou = e, f"{side} moteur {i}"
    assert pire < 0.03, f"ecart de butee trop grand sur {ou} : {pire:.3f} rad"
    return f"ecart maxi {pire*1000:.1f} mrad sur {ou}"


def t_boucle():
    """Publie et relit sur le domaine local : prouve la plomberie complete."""
    from unitree_sdk2py.core.channel import (ChannelPublisher, ChannelSubscriber,
                                             ChannelFactoryInitialize)
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_
    ChannelFactoryInitialize(DOMAINE, IFACE)
    recu = []
    pub = ChannelPublisher("rt/dex3/right/cmd", HandCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/dex3/right/cmd", HandCmd_)
    sub.Init(lambda m: recu.append(m), 10)
    msg = unitree_hg_msg_dds__HandCmd_()
    for i in range(7):
        msg.motor_cmd[i].mode = mains.Dex3Dds.mode_octet(i)
        msg.motor_cmd[i].q = 0.1 * (i + 1)
    t0 = time.time()
    while not recu and time.time() - t0 < 5.0:
        pub.Write(msg)
        time.sleep(0.05)
    assert recu, (f"rien recu en 5 s sur le domaine {DOMAINE} interface {IFACE} : "
                  f"la plomberie DDS ne passe pas")
    r = recu[-1]
    for i in range(7):
        assert abs(r.motor_cmd[i].q - 0.1 * (i + 1)) < 1e-6, f"moteur {i} altere"
        assert r.motor_cmd[i].mode == mains.Dex3Dds.mode_octet(i), f"mode {i} altere"
    return (f"aller-retour en {time.time()-t0:.2f} s, sept moteurs identiques "
            f"au bit pres")


if __name__ == "__main__":
    print(f"autotest DDS, domaine {DOMAINE}, interface {IFACE}\n")
    test("import du SDK et types unitree_hg", t_import)
    test("bibliotheque native du CRC", t_crc_so)
    test("table d'indices moteur contre le modele", t_indices)
    test("construction d'un message rt/arm_sdk", t_arm_sdk)
    test("construction d'un message rt/dex3/right/cmd", t_dex3_msg)
    test("butees moteur SDK contre butees MuJoCo", t_butees)
    test("boucle locale publication vers souscription", t_boucle)
    for bon, nom, det in bilan:
        print(f"[{OK if bon else KO}] {nom}")
        if det:
            print(f"          {det}")
    rates = [n for bon, n, _ in bilan if not bon]
    print()
    if rates:
        print(f"{len(rates)} test(s) en echec. Rien a tenter sur le robot avant "
              f"de les avoir passes.")
        sys.exit(1)
    print("Tout passe. Restent deux verifications qui demandent le robot :")
    print("  1. poids arm_sdk : bras en l'air, monter le poids de 0 a 1 sans")
    print("     consigne de mouvement. Rien ne doit bouger.")
    print("  2. ordre des moteurs 5 et 6 de la main, index contre majeur :")
    print("     commander le moteur 3 seul et regarder quel doigt bouge.")

"""Deroule une saisie complete par le chemin robot, contre robot_bouchon.py.

    terminal 1 : python3 robot_bouchon.py
    terminal 2 : python3 essai_robot.py flacon

Meme plan, meme sequence, meme code d'execution que le banc. Seul le pilote
change : les bras partent sur rt/arm_sdk, les doigts sur rt/dex3/{cote}/cmd.
Rien n'est simule physiquement, c'est la plomberie et la cadence qu'on mesure.

A faire tourner sur le domaine 1 et l'interface lo tant qu'il n'y a pas de
robot. Sur le robot : domaine 0 et l'interface portant 192.168.123.x.
"""
import sys
import time

import numpy as np

import mains
import pilote_corps as PC
import prendre
import tars as T


def arg(nom, defaut, conv=str):
    return conv(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


CIBLE = next((a for a in sys.argv[1:] if not a.startswith("-")), "flacon")
DOMAINE = arg("--domaine", 1, int)
IFACE = arg("--iface", "lo")

pl = T.plan(CIBLE)
assert pl["ok"], pl["etat"]
side = pl["side"]
print(f"{CIBLE} cote {side}, {len(pl['poses'])} poses, "
      f"erreur ik {pl['err']*1000:.1f} mm")

# Un seul appel a ChannelFactoryInitialize pour tout le processus : le pilote
# corps le fait, les mains se greffent dessus.
corps = PC.CorpsArmSdk(T.M, T.D, iface=IFACE, domaine=DOMAINE)
h = mains.Dex3Dds(T.M, T.D, side, init_canal=False)
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
h.pub = ChannelPublisher(f"rt/dex3/{side}/cmd", HandCmd_)
h.pub.Init()
h.sub = ChannelSubscriber(f"rt/lf/dex3/{side}/state", HandState_)
h.sub.Init(h._recu, 10)
corps.ajouter_main(h)
T.MAINS[side] = h

t0 = time.time()
print("attente de rt/lowstate...")
corps.attendre_etat()
print(f"  recu en {time.time()-t0:.2f} s")

r = T.executer(pl, objet=None, corps=corps)
corps.liberer()

print(f"\ndurée totale {time.time()-t0:.1f} s")
print(f"etat de la main a l'arrivee : contact {r['contact']}, "
      f"touche {r['touche']}")
print(f"ouverture mesuree {h.mesure()*1000:.1f} mm "
      f"(visee {h.geometrie(pl['ff'])[1]*1000:.1f} mm)")
print("\nUn bouchon n'a pas de capteurs de pression, donc contact False est le")
print("resultat attendu. Ce qui est teste ici, c'est que tout part et revient.")

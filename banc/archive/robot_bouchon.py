"""Faux robot : publie rt/lowstate et journalise ce qu'on lui envoie.

    python3 robot_bouchon.py                 # domaine 1, interface lo
    python3 robot_bouchon.py --domaine 1 --iface lo

A lancer dans un terminal, puis le code de commande dans un autre. Permet de
derouler tout le chemin robot sans robot : montee du poids, rampes, routage des
doigts vers leur topic, cadence. C'est le bouchon de la feuille de route,
applique au lien DDS.

Il se comporte comme un asservissement parfait : ce qu'il recoit en consigne, il
le republie en position mesuree au cycle suivant. Donc la pose tenue pendant la
montee du poids est coherente, et les rampes partent de la bonne position.

Ce qu'il ne simule pas : la physique, les capteurs de pression de la main, et
surtout le service de mouvement haut niveau. Le melange par poids ne se verifie
donc pas ici, seulement sur le robot.
"""
import sys
import threading
import time

import numpy as np

from unitree_sdk2py.core.channel import (ChannelPublisher, ChannelSubscriber,
                                         ChannelFactoryInitialize)
from unitree_sdk2py.idl.default import (unitree_hg_msg_dds__LowState_,
                                        unitree_hg_msg_dds__HandState_)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import (LowCmd_, LowState_,
                                                    HandCmd_, HandState_)

I_POIDS = 29


def arg(nom, defaut, conv=str):
    return conv(sys.argv[sys.argv.index(nom) + 1]) if nom in sys.argv else defaut


class Bouchon:
    def __init__(self, domaine=1, iface="lo", hz=200.0):
        assert domaine != 0, "domaine 0 refuse, c'est celui du vrai robot"
        ChannelFactoryInitialize(domaine, iface)
        self.dt = 1.0 / hz
        self.etat = unitree_hg_msg_dds__LowState_()
        self.mains = {}
        self.vu = {"arm_sdk": 0, "left": 0, "right": 0}
        self.poids = []
        self.art = set()
        self.t0 = None
        self.pub = ChannelPublisher("rt/lowstate", LowState_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/arm_sdk", LowCmd_)
        self.sub.Init(self._cmd_bras, 10)
        self.sub_m = {}
        for cote in ("left", "right"):
            st = unitree_hg_msg_dds__HandState_()
            p = ChannelPublisher(f"rt/lf/dex3/{cote}/state", HandState_)
            p.Init()
            self.mains[cote] = (st, p)
            s = ChannelSubscriber(f"rt/dex3/{cote}/cmd", HandCmd_)
            s.Init(lambda m, c=cote: self._cmd_main(m, c), 10)
            self.sub_m[cote] = s

    def _top(self):
        if self.t0 is None:
            self.t0 = time.time()
        return time.time() - self.t0

    def _cmd_bras(self, msg):
        t = self._top()
        self.vu["arm_sdk"] += 1
        w = float(msg.motor_cmd[I_POIDS].q)
        self.poids.append((t, w))
        for i in range(29):
            c = msg.motor_cmd[i]
            if c.kp != 0.0 or c.q != 0.0:
                self.art.add(i)
                self.etat.motor_state[i].q = c.q      # asservissement parfait
                self.etat.motor_state[i].tau_est = 0.0

    def _cmd_main(self, msg, cote):
        self._top()
        self.vu[cote] += 1
        st, _ = self.mains[cote]
        for i in range(7):
            st.motor_state[i].q = msg.motor_cmd[i].q

    def tourner(self):
        print("bouchon pret : publie rt/lowstate, ecoute rt/arm_sdk et "
              "rt/dex3/*/cmd. Ctrl-C pour le bilan.", flush=True)
        dernier, vus = time.time(), dict(self.vu)
        try:
            while True:
                self.pub.Write(self.etat)
                for st, p in self.mains.values():
                    p.Write(st)
                time.sleep(self.dt)
                if time.time() - dernier > 2.0:
                    if self.vu != vus:
                        w = self.poids[-1][1] if self.poids else 0.0
                        print(f"  arm_sdk {self.vu['arm_sdk']:6d}  "
                              f"dex3 g {self.vu['left']:5d} d {self.vu['right']:5d}"
                              f"  poids {w:.2f}  "
                              f"articulations {len(self.art)}", flush=True)
                        vus = dict(self.vu)
                    dernier = time.time()
        except KeyboardInterrupt:
            pass
        self.bilan()

    def bilan(self):
        print("\n--- bilan du bouchon ---")
        print(f"messages recus : rt/arm_sdk {self.vu['arm_sdk']}, "
              f"dex3 gauche {self.vu['left']}, dex3 droite {self.vu['right']}")
        if self.art:
            print(f"articulations commandees : {sorted(self.art)}")
        if self.poids:
            w = np.array([x for _, x in self.poids])
            t = np.array([x for x, _ in self.poids])
            mont = next((tt for tt, ww in self.poids if ww >= 0.999), None)
            print(f"poids : min {w.min():.2f} max {w.max():.2f}, "
                  f"atteint 1.00 a t={mont:.2f} s" if mont is not None
                  else f"poids : min {w.min():.2f} max {w.max():.2f}, "
                       f"jamais a 1.00")
            if len(t) > 2:
                print(f"cadence moyenne : {len(t)/max(t[-1]-t[0],1e-6):.0f} Hz "
                      f"sur {t[-1]-t[0]:.1f} s")


if __name__ == "__main__":
    Bouchon(domaine=arg("--domaine", 1, int), iface=arg("--iface", "lo")).tourner()

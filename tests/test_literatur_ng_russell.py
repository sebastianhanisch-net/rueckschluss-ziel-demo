"""Schicht Literatur (ORACLE-PLAYBOOK §5): Ng und Russell (2000), „Algorithms for Inverse Reinforcement Learning“, ICML 2000.

Gelesen und getestet sind nur: Theorem 2 (Bellman-Optimalität), Theorem 3 (Abschnitt 3.1: π ist für R optimal genau dann, wenn (P_a1 − P_a)(I − γ P_a1)⁻¹ R ⪰ 0 für alle a ≠ a1) samt den Bemerkungen
„R = 0 und jede Konstante erfüllen die Ungleichungen“ und „strikte Ungleichungen ⇒ die einzige optimale Politik“ (Letzteres im Gang gegen Aufzählung aller Politiken: tests/test_oracle_rueckschluss.py).
Die Theoremnummern stammen aus der ICML-Fassung. Abschnitt 4 und folgende wurden nicht gelesen; es gibt hier keinen Test, der eine Aussage daraus behauptet.
Diese Demo wendet Theorem 3 zustandsweise an (Zeile s mit den Übergängen der Aktion π(s)); der Test zeigt, dass diese Lesart mit Theorem 2 übereinstimmt, nicht dass sie der Wortlaut der Quelle ist."""

import numpy as np

import rsz_algorithm as A
import rsz_evaluation as ev
import rsz_welt as W
from rsz_rng import SplitMix64


def kandidaten(inst, rng):
    """Belohnungen, die teils die Politik des Experten erklären und teils nicht: gleichverteilt, verrauschte wahre Belohnung (zwei Stärken), skalierte wahre Belohnung, verschobene wahre Belohnung."""
    lab = inst.lab
    S = lab.n_zustaende
    wahr = A.wahre_belohnung(lab)
    liste = [np.array([2 * rng.random() - 1 for _ in range(S)]) for _ in range(20)]
    liste += [wahr + 0.002 * np.array([rng.normal() for _ in range(S)]) for _ in range(15)]
    liste += [wahr + 0.05 * np.array([rng.normal() for _ in range(S)]) for _ in range(15)]
    liste += [wahr * 0.5, wahr * 3.0, wahr + 0.7, wahr - 2.0]
    return liste


def test_theorem_3_stimmt_mit_der_bellman_optimalitaet_ueberein_auf_zehn_mal_zehn():
    verschieden, gesamt, erklaerend = 0, 0, 0
    for seed in range(100000, 100012):
        inst = W.baue_labyrinth(10, 22, seed, 10)
        lab = inst.lab
        paare = [(s, int(inst.aktion[s])) for s in range(lab.n_zustaende) if s != lab.ziel]
        for R in kandidaten(inst, SplitMix64(seed)):
            q = A.erklaert(lab, R, paare)
            m = A.thm3_erfuellt(lab.P, inst.aktion, R)
            verschieden += q != m
            erklaerend += q
            gesamt += 1
    assert gesamt == 12 * 54 == 648
    assert verschieden == 0
    assert erklaerend == 106                                              # beide Ausgänge kommen vor: 106 erklärende, 542 nicht erklärende Belohnungen (48 sicher erklärende: skaliert und verschoben)


def test_belohnung_null_und_jede_konstante_erklaeren_jede_politik():
    rng = SplitMix64(17)
    for seed in (100000, 100007):
        for rutschen in (0, 10, 20):
            inst = W.baue_labyrinth(10, 22, seed, rutschen)
            S = inst.lab.n_zustaende
            for _ in range(5):
                pi = np.array([rng.below(4) for _ in range(S)])
                for c in (0.0, 1.0, -0.37, 5.5):
                    assert A.thm3_erfuellt(inst.lab.P, pi, np.full(S, c), tol=1e-9)


def test_wahre_belohnung_und_nur_ziel_erklaeren_den_experten_in_jedem_der_40_labyrinthe():
    for rutschen in (0, 10, 20):
        zaehler = {"wahr": 0, "nur Ziel": 0, "null": 0}
        for _seed, inst in ev.feste_instanzen(10, 22, rutschen):
            lab = inst.lab
            S = lab.n_zustaende
            zaehler["wahr"] += A.thm3_erfuellt(lab.P, inst.aktion, A.wahre_belohnung(lab))
            zaehler["nur Ziel"] += A.thm3_erfuellt(lab.P, inst.aktion, A.nur_ziel(lab))
            zaehler["null"] += A.thm3_erfuellt(lab.P, inst.aktion, np.zeros(S))
        assert zaehler == {"wahr": 40, "nur Ziel": 40, "null": 40}, rutschen

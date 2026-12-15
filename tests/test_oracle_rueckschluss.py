"""Orakel (ORACLE-PLAYBOOK): unabhängige Rechenwege für die Bausteine dieser Demo.

* Q* (Politikiteration der Demo) gegen Value Iteration (`experte.value_iteration`, ein anderes Verfahren und eine andere Datei).
* „Die Politik des Experten ist optimal für R“ (Theorem 3 in Matrixform) gegen **Aufzählung aller 4^6 = 4096 Politiken** des Gangs mit exakt ausgewerteten Werten V^π (Brute Force, ohne Theorem 3 und ohne Q*).
* Das lineare Programm (Mindestrand) gegen zufällige zulässige Punkte und zufällige Verschiebungen seiner Lösung sowie gegen einen zweiten HiGHS-Algorithmus (Simplex gegen Innere Punkte).
* Die Lösung des LP erfüllt Theorem 3 in jeder Zeile, die sie verlangt hat."""

import numpy as np
import pytest

import experte as EX
import rsz_algorithm as A
import rsz_constants as C
import rsz_welt as W
from rsz_rng import SplitMix64

GAMMA = EX.GAMMA


@pytest.fixture(scope="module")
def klein():
    return W.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0)


def _zufall(rng, n, breite=1.0):
    return np.array([breite * (2.0 * rng.random() - 1.0) for _ in range(n)])


def test_q_stern_gegen_value_iteration_fuer_zustandsbelohnungen():
    rng = SplitMix64(31)
    for seed in (100000, 100003, 100011):
        for rutschen in (0, 10, 20):
            inst = W.baue_labyrinth(6, 22, seed, rutschen)
            lab = inst.lab
            for _ in range(3):
                Rs = _zufall(rng, lab.n_zustaende)
                V, _pol, _n = EX.value_iteration(lab.P, np.repeat(Rs[:, None], 4, axis=1))
                Q_vi = EX.q_werte(lab.P, np.repeat(Rs[:, None], 4, axis=1), V)
                assert np.allclose(A.optimal_q(lab.P, Rs), Q_vi, atol=1e-7), (seed, rutschen)


def _alle_politiken(klein):
    """Alle 4^6 Politiken des Gangs (das Ziel hat eine feste Aktion) mit (I - γ P_π)^-1 je Politik, in einem Stapel."""
    lab = klein.lab
    S = lab.n_zustaende
    frei = [s for s in range(S) if s != lab.ziel]
    pis = np.zeros((4 ** len(frei), S), dtype=int)
    for i in range(pis.shape[0]):
        rest = i
        for s in frei:
            pis[i, s] = rest % 4
            rest //= 4
    P_pi = lab.P[np.arange(S)[None, :], pis]                              # (4096, S, S)
    minv = np.linalg.inv(np.eye(S)[None] - GAMMA * P_pi)
    index_experte = int(np.flatnonzero((pis == klein.aktion[None, :]).all(axis=1))[0])
    return pis, minv, index_experte


def test_theorem_3_gegen_aufzaehlung_aller_politiken_im_gang(klein):
    """Der Experte ist für R optimal genau dann, wenn sein Wert V^π(s) in jedem Zustand den größten aller 4096 Werte erreicht. Die Aufzählung benutzt weder Theorem 3 noch Q*."""
    lab = klein.lab
    pis, minv, ie = _alle_politiken(klein)
    rng = SplitMix64(7)
    ja, nein, strikt = 0, 0, 0
    for _ in range(3000):
        R = _zufall(rng, lab.n_zustaende)
        werte = minv @ R                                                  # (4096, S): V^π für jede Politik
        optimal = bool((werte[ie] >= werte.max(axis=0) - 1e-9).all())
        thm3 = A.thm3_erfuellt(lab.P, klein.aktion, R, tol=0.0)
        assert optimal == thm3
        ja += thm3
        nein += not thm3
        if thm3:
            raender = [(M @ R)[s] for M in A.thm3_zeilen(lab.P, klein.aktion) for s in range(lab.n_zustaende) if s != lab.ziel and M[s].any()]
            if min(raender) > 1e-6:                                       # strikte Ungleichungen: die Politik ist die einzige optimale (Bemerkung der Quelle)
                strikt += 1
                assert int((werte >= werte.max(axis=0) - 1e-9).all(axis=1).sum()) == 1
    assert ja > 200 and nein > 200 and strikt > 100                       # beide Ausgänge und der strikte Fall kommen vor


def test_thm3_stimmt_mit_der_q_pruefung_der_demo_ueberein_im_gang(klein):
    lab = klein.lab
    paare = [(s, int(klein.aktion[s])) for s in range(lab.n_zustaende) if s != lab.ziel]
    rng = SplitMix64(11)
    for _ in range(300):
        R = _zufall(rng, lab.n_zustaende)
        assert A.erklaert(lab, R, paare) == A.thm3_erfuellt(lab.P, klein.aktion, R, tol=A.TOL)


def _zeilen_und_ziel(klein, lam):
    lab = klein.lab
    zeilen = np.array([M[s] for M in A.thm3_zeilen(lab.P, klein.aktion) for s in range(lab.n_zustaende) if s != lab.ziel and M[s].any()])

    def ziel(R):
        return float((zeilen @ R).min() - lam * np.abs(R).sum())
    return zeilen, ziel


def test_mindestrand_lp_ist_nicht_schlechter_als_zufaellige_zulaessige_punkte(klein):
    lab = klein.lab
    lam = 1e-3
    paare = [(s, int(klein.aktion[s])) for s in range(lab.n_zustaende) if s != lab.ziel]
    R_lp, _r, ok = A.rueckschluss_ganze_politik(lab, paare, "mind", lam)
    assert ok
    zeilen, ziel = _zeilen_und_ziel(klein, lam)
    z_lp = ziel(R_lp)
    assert (zeilen @ R_lp >= -1e-6).all() and (np.abs(R_lp) <= 1.0 + 1e-9).all()
    rng = SplitMix64(5)
    zulaessig = 0
    for _ in range(40000):
        R = _zufall(rng, lab.n_zustaende)
        if (zeilen @ R >= 0).all():
            zulaessig += 1
            assert ziel(R) <= z_lp + 1e-7
    assert zulaessig > 1000
    for _ in range(3000):                                                 # kleine Verschiebungen der LP-Lösung bleiben zulässig oder werden nicht besser
        R = np.clip(R_lp + _zufall(rng, lab.n_zustaende, 0.05), -1.0, 1.0)
        if (zeilen @ R >= 0).all():
            assert ziel(R) <= z_lp + 1e-7


@pytest.mark.parametrize("art,lam", (("mind", 1e-3), ("rand", 1e-3), ("mind", 0.0)))
def test_lp_simplex_und_innere_punkte_geben_dieselbe_belohnung_im_gang(klein, art, lam):
    paare = [(s, int(klein.aktion[s])) for s in range(klein.lab.n_zustaende) if s != klein.lab.ziel]
    ds, _r, _ok = A.rueckschluss_ganze_politik(klein.lab, paare, art, lam, methode="highs-ds")
    ipm, _r, _ok = A.rueckschluss_ganze_politik(klein.lab, paare, art, lam, methode="highs-ipm")
    assert np.allclose(ds, ipm, atol=1e-6)


def test_die_loesung_der_regel_e_erfuellt_theorem_3_in_allen_zeilen_ihrer_letzten_runde():
    """Regel E: nach der letzten Runde sind die Paare optimal (Q*); die gierige Politik mit den Paaren erfüllt Theorem 3 für die Belohnung (Matrixform)."""
    for seed in (100000, 100002, 100005):
        inst = W.baue_labyrinth(10, 22, seed, 10)
        paare = W.paare_aus(W.experten_laeufe(inst, seed, 3))
        R, _runden, ok = A.rueckschluss(inst.lab, paare, 2, 1e-3)
        assert ok
        pi = A.gierig(A.optimal_q(inst.lab.P, R))
        for s, a in paare:
            pi[s] = a
        assert A.thm3_erfuellt(inst.lab.P, pi, R, tol=A.TOL)

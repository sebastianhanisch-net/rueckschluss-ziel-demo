"""Eigenschaften (ORACLE-PLAYBOOK): Aussagen, die für jede Eingabe der Klasse gelten müssen, an vielen Labyrinthen geprüft."""

import numpy as np
import pytest

import rsz_algorithm as A
import rsz_constants as C
import rsz_evaluation as ev
import rsz_welt as W
from rsz_rng import SplitMix64


def _instanzen(rutschen, anzahl=6):
    return [(seed, W.baue_labyrinth(10, 22, seed, rutschen)) for seed in range(100000, 100000 + anzahl)]


def test_verschiebung_und_skalierung_der_belohnung_aendern_nicht_ob_sie_den_experten_erklaert():
    """M_a · 1 = 0 (die Zeilen von (P_π − P_a) summieren sich zu 0), also M_a (R + c·1) = M_a R; mit c' > 0 ändert sich nur der Betrag der Zeilen."""
    rng = SplitMix64(3)
    for rutschen in (0, 10):
        for seed, inst in _instanzen(rutschen, 4):
            lab = inst.lab
            S = lab.n_zustaende
            for M in A.thm3_zeilen(lab.P, inst.aktion):
                assert np.allclose(M @ np.ones(S), 0.0, atol=1e-10)
            for R in (A.wahre_belohnung(lab) + 0.02 * np.array([rng.normal() for _ in range(S)]), np.array([2 * rng.random() - 1 for _ in range(S)]), A.wahre_belohnung(lab)):
                ref = A.thm3_erfuellt(lab.P, inst.aktion, R, tol=1e-9)
                for c in (-3.0, 0.4, 7.0):
                    assert A.thm3_erfuellt(lab.P, inst.aktion, R + c, tol=1e-9) == ref
                for faktor in (0.1, 2.5, 40.0):
                    assert A.thm3_erfuellt(lab.P, inst.aktion, faktor * R, tol=1e-9) == ref


def test_die_politik_zu_einer_belohnung_hat_keinen_negativen_regret_in_der_stichprobe():
    """Der Experte ist für den Horizont T nicht exakt optimal (er rechnet mit γ); in dieser Stichprobe von 3 · 6 · 25 Belohnungen liegt kein Regret unter −1e-6."""
    rng = SplitMix64(23)
    kleinster = np.inf
    for rutschen in (0, 10, 20):
        for _seed, inst in _instanzen(rutschen):
            S = inst.lab.n_zustaende
            for k in range(25):
                R = np.array([2 * rng.random() - 1 for _ in range(S)]) if k < 15 else A.wahre_belohnung(inst.lab) + 0.3 * np.array([rng.normal() for _ in range(S)])
                kleinster = min(kleinster, A.bewerte_belohnung(inst, R).regret)
    assert kleinster >= -1e-6


def test_der_mindestrand_der_lp_loesung_ist_mindestens_so_gross_wie_der_der_wahren_belohnung():
    """Die wahre Belohnung (−1 / 0) ist für |R| ≤ 1 zulässig; mit λ = 0 darf die Lösung des Mindestrand-LP ihren kleinsten Rand nur um den Abstand der zweiten Stufe (A.GLEICHSTAND_ABSTAND, die Auswahl unter den fast optimalen) unterbieten (ganze Politik, Rutschen 10 %)."""
    for _seed, inst in _instanzen(10, 6):
        lab = inst.lab
        paare = [(s, int(inst.aktion[s])) for s in range(lab.n_zustaende) if s != lab.ziel]
        R, _r, ok = A.rueckschluss_ganze_politik(lab, paare, "mind", 0.0)
        assert ok
        zeilen = np.vstack([M[[s for s in range(lab.n_zustaende) if s != lab.ziel]] for M in A.thm3_zeilen(lab.P, inst.aktion)])
        zeilen = zeilen[(zeilen != 0).any(axis=1)]
        assert (zeilen @ R).min() >= (zeilen @ A.wahre_belohnung(lab)).min() - A.GLEICHSTAND_ABSTAND - 1e-7


def test_ohne_rutschen_aendert_n_die_zurueckgerechnete_belohnung_nicht():
    """Ohne Rutschen liefert jeder Lauf dieselben Paare: mit 1 und mit 8 Läufen sind Daten und Ergebnis dieselben."""
    for seed, inst in _instanzen(0, 5):
        eins = W.paare_aus(W.experten_laeufe(inst, seed, 1))
        acht = W.paare_aus(W.experten_laeufe(inst, seed, 8))
        assert set(acht) == set(eins) and len(acht) == 8 * len(eins)
        R1, _a, _b = A.rueckschluss(inst.lab, eins, 0, 1e-3)
        R8, _c, _d = A.rueckschluss(inst.lab, acht, 0, 1e-3)
        assert np.allclose(R1, R8)


def test_die_reihenfolge_der_paare_aendert_das_ergebnis_nicht():
    for seed, inst in _instanzen(10, 4):
        paare = W.paare_aus(W.experten_laeufe(inst, seed, 3))
        for regel in (0, 1, 2):
            R, _r, _o = A.rueckschluss(inst.lab, paare, regel, 1e-3)
            R2, _r2, _o2 = A.rueckschluss(inst.lab, paare[::-1], regel, 1e-3)
            assert np.allclose(R, R2)


def test_regel_e_erklaert_die_laeufe_immer_und_regel_a_hoert_nach_hoechstens_40_runden_auf():
    for seed, inst in _instanzen(10, 8):
        paare = W.paare_aus(W.experten_laeufe(inst, seed, 3))
        for regel in (0, 1, 2):
            R, runden, ok = A.rueckschluss(inst.lab, paare, regel, 1e-3)
            assert ok == A.erklaert(inst.lab, R, paare)
            assert 1 <= runden <= C.MAX_RUNDEN
            if regel == 2:
                assert ok and runden == 4


def test_die_einstufung_ist_monoton_im_regret_des_rueckschlusses():
    for klonen in (0.0, 0.3, 4.0, 11.16):
        stufen = [ev.einstufung(r, klonen) for r in np.linspace(0.0, 3 * max(klonen, 1.0), 61)]
        rang = {"besser": 0, "gleichauf": 1, "schlechter": 2}
        assert [rang[s] for s in stufen] == sorted(rang[s] for s in stufen)


@pytest.mark.parametrize("lam", C.LAMBDAS)
def test_die_lp_loesung_haelt_die_schranke_r_max_und_ist_endlich(lam):
    for seed, inst in _instanzen(10, 3):
        paare = W.paare_aus(W.experten_laeufe(inst, seed, 2))
        for regel in (0, 1, 2):
            R, _r, _o = A.rueckschluss(inst.lab, paare, regel, lam)
            assert np.isfinite(R).all() and (np.abs(R) <= A.R_MAX + 1e-9).all()

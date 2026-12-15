"""Kern gegen Handrechnung (DEMO-PLAYBOOK §1b): das 4 x 4-Labyrinth mit Zufalls-Seed 422 ohne Rutschen, sieben Felder, mit Brüchen nachgerechnet.

Regale (1) und freie Felder (0), Zeile 0 oben:
    1 0 0 0      erreichbare Felder (Zeile, Spalte) als Zustände 0 bis 6:
    0 0 1 1      0 = (0,1), 1 = (0,2), 2 = (0,3) Ziel, 3 = (1,0), 4 = (1,1), 5 = (2,0), 6 = (3,0) Start
    0 1 0 0      Experte: 6 N, 5 N, 3 O, 4 N, 0 O, 1 O (Norden 0, Osten 1): sechs Schritte, Rückgabe -5 + 9 = 4
    0 1 0 0
Zustandsbelohnung R = -1 außerhalb des Ziels, 0 im Ziel, γ = 99/100. Für den Weg des Experten ist V(s) = -(1 + γ + ... + γ^(k-1)), k = Schritte bis zum Ziel; wählt der Roboter stattdessen
eine Richtung gegen Wand oder Regal (er bleibt stehen), verliert er V(nächstes) - V(hier) = γ^(k-1) (die Zeile von Theorem 3, Ng und Russell 2000, Abschnitt 3.1); der Unterschied der Q-Werte ist das γ-Fache, γ^k."""

from fractions import Fraction as F

import numpy as np
import pytest

import bewertung as B
import rsz_algorithm as A
import rsz_constants as C
import rsz_welt as W

N, O = 0, 1
GAMMA = F(99, 100)
WEG = {6: 6, 5: 5, 3: 4, 4: 3, 0: 2, 1: 1}                              # Zustand -> Schritte bis zum Ziel auf dem Weg des Experten


@pytest.fixture(scope="module")
def klein():
    return W.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0)


def _bruch(x) -> F:
    f = F(float(x))
    assert f in (0, 1), "ohne Rutschen sind alle Übergänge 0 oder 1"
    return f


def _loese(a, b):
    """Gauß-Jordan mit Brüchen: löst a x = b (a quadratisch, regulär)."""
    n = len(a)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        m[c] = [x / m[c][c] for x in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                m[r] = [x - m[r][c] * y for x, y in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]


def _q_exakt(inst, pi, R):
    """Q^π(s, a) = R(s) + γ Σ_t P_a(s, t) V^π(t) mit Brüchen; V^π aus (I - γ P_π) V = R."""
    lab = inst.lab
    S = lab.n_zustaende
    P = [[[_bruch(lab.P[s, a, t]) for t in range(S)] for a in range(4)] for s in range(S)]
    a_mat = [[(F(1) if i == j else F(0)) - GAMMA * P[i][pi[i]][j] for j in range(S)] for i in range(S)]
    V = _loese(a_mat, R)
    return [[R[s] + GAMMA * sum(P[s][a][t] * V[t] for t in range(S)) for a in range(4)] for s in range(S)], V


def test_das_labyrinth_hat_sieben_felder_und_den_handgerechneten_experten(klein):
    lab = klein.lab
    assert lab.wand.astype(int).tolist() == [[1, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 0], [0, 1, 0, 0]]
    assert lab.zellen == ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (2, 0), (3, 0)) and (lab.start, lab.ziel, klein.T) == (6, 2, 32)
    assert klein.aktion.tolist() == [O, O, N, O, N, N, N]
    assert B.rueckgabe(lab, klein.experte, klein.T) == pytest.approx(4.0)
    laeufe = W.experten_laeufe(klein, C.KLEIN_SEED, 4)
    assert laeufe[0] == [(6, N), (5, N), (3, O), (4, N), (0, O), (1, O)] and all(l == laeufe[0] for l in laeufe)   # ohne Rutschen jedes Mal derselbe Weg


def test_theorem_3_zeilen_gegen_bruchrechnung_fuer_die_wahre_belohnung(klein):
    """Alle 18 Ungleichungen (6 Zustände mal 3 andere Richtungen) mit Brüchen: Q^π(s, π(s)) - Q^π(s, a). Die Gleitkomma-Matrix (I - γ P_π)^-1 liefert dieselben Werte."""
    R = [F(-1)] * 7
    R[2] = F(0)
    q, _v = _q_exakt(klein, klein.aktion, R)
    # Zeile von Theorem 3 = (P_π − P_a)(s) · V^π = (Q^π(s, π(s)) − Q^π(s, a)) / γ: dasselbe Vorzeichen, γ > 0
    exakt = {(s, a): (q[s][int(klein.aktion[s])] - q[s][a]) / GAMMA for s in WEG for a in range(4) if a != klein.aktion[s]}
    assert len(exakt) == 18 and all(m >= 0 for m in exakt.values())
    M = A.thm3_zeilen(klein.lab.P, klein.aktion)
    gleit = A.wahre_belohnung(klein.lab)
    for (s, a), wert in exakt.items():
        assert float(wert) == pytest.approx(float((M[a] @ gleit)[s]), abs=1e-12), (s, a)
    # Richtungen gegen Wand oder Regal (der Roboter bleibt stehen): Zeile genau γ^(k-1), der Unterschied der Q-Werte γ^k
    bleibt = [(s, a) for (s, a) in exakt if klein.lab.P[s, a, s] == 1.0]
    assert len(bleibt) >= 10
    for s, a in bleibt:
        assert exakt[(s, a)] == GAMMA ** (WEG[s] - 1), (s, a)
        assert q[s][int(klein.aktion[s])] - q[s][a] == GAMMA ** WEG[s], (s, a)
    assert exakt[(6, O)] == F(99, 100) ** 5 and 0.950 < float(exakt[(6, O)]) < 0.951 and 0.941 < float(F(99, 100) ** 6) < 0.942


def test_konstante_belohnung_erklaert_jede_politik_exakt(klein):
    """R = c überall: alle Ränder sind genau 0 (Bemerkung der Quelle), für jede der 4^6 = 4096 Politiken; hier mit Brüchen für die Politik des Experten und einige andere."""
    for pi in (klein.aktion.tolist(), [N] * 7, [O, N, N, O, O, N, O], [3, 2, 1, 0, 3, 2, 1]):
        q, _v = _q_exakt(klein, pi, [F(1, 2)] * 7)
        assert all(q[s][pi[s]] - q[s][a] == 0 for s in WEG for a in range(4))


def test_belohnung_null_laesst_den_roboter_gegen_die_wand_laufen_regret_36(klein):
    lab = klein.lab
    politik = A.politik_aus_belohnung(lab, np.zeros(7))
    assert politik.tolist() == [N] * 7                                    # Gleichstand überall: kleinster Index = Norden
    s, rueck, ziel_erreicht = lab.start, 0, False
    for _ in range(klein.T):
        if s == lab.ziel:
            ziel_erreicht = True
            break
        s_neu = int(np.argmax(lab.P[s, politik[s]]))
        rueck += 9 if s_neu == lab.ziel else -1
        s = s_neu
    assert not ziel_erreicht and rueck == -32 and 4 - rueck == 36
    bew = A.bewerte_belohnung(klein, np.zeros(7))
    assert bew.rueckgabe_lerner == pytest.approx(-32.0) and bew.regret == pytest.approx(36.0)


def test_wahre_belohnung_und_nur_ziel_geben_den_weg_des_experten(klein):
    for R in (A.wahre_belohnung(klein.lab), A.nur_ziel(klein.lab)):
        assert A.politik_aus_belohnung(klein.lab, R).tolist() == klein.aktion.tolist()
        assert A.bewerte_belohnung(klein, R).regret == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("regel", (0, 1, 2))
def test_rueckschluss_aus_dem_einen_lauf_findet_eine_erklaerende_belohnung_mit_regret_0(klein, regel):
    paare = W.paare_aus(W.experten_laeufe(klein, C.KLEIN_SEED, 1))
    R, runden, ok = A.rueckschluss(klein.lab, paare, regel, 1e-3)
    assert ok and A.erklaert(klein.lab, R, paare)
    assert R[2] == pytest.approx(1.0, abs=1e-6)                           # Ziel: größter erlaubter Wert
    assert all(-1.0 - 1e-6 <= R[s] <= -0.9 for s in WEG)                  # übrige Felder: zwischen -1 und -0,9
    assert A.bewerte_belohnung(klein, R).regret == pytest.approx(0.0, abs=1e-9)
    if regel in (0, 1):
        assert runden == 1                                                # die Läufe zeigen jedes Feld: die erste Runde erklärt sie schon
    else:
        assert runden == 1 + 3


def test_die_belohnung_der_stuecke_davor_und_die_zustandsbelohnung_haben_dieselbe_optimale_politik_im_gang(klein):
    """−1 je Schritt und +9 bei Ankunft (Vehikel) gegen −1 außerhalb des Ziels und 0 im Ziel: gleiche gierige Politik (Rechnung: README, Theorem-Abschnitt)."""
    from experte import experten_politik
    assert experten_politik(klein.lab).tolist() == A.politik_aus_belohnung(klein.lab, A.wahre_belohnung(klein.lab)).tolist()

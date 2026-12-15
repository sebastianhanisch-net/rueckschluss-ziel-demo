"""Kern: Rückschluss von Zustand-Aktion-Paaren des Experten auf eine Belohnung (Zustandsbelohnung R(s), bekanntes Übergangsmodell).

Quelle (Lesung beim Planen: Abstract, Einleitung, Abschnitt 2 und 3 bis 3.2, am Originaltext nicht erneut gegengeprüft): Ng und Russell (2000), „Algorithms for Inverse Reinforcement Learning“, ICML 2000.

* **Theorem 2** (Bellman-Optimalität): Eine Politik ist für R optimal genau dann, wenn in jedem Zustand die gewählte Aktion Q*(s, a) maximiert.
* **Theorem 3** (Abschnitt 3.1, endlicher Zustandsraum, bekannte Übergangsmatrizen P_a, 0 < γ < 1): Die Politik π ≡ a1 ist optimal genau dann, wenn
  (P_a1 − P_a) (I − γ P_a1)⁻¹ R ⪰ 0 für alle Aktionen a ≠ a1. Diese Demo wendet es **zustandsweise** an (Zeile s nimmt die Übergänge der Aktion π(s)), das ist dieselbe Aussage,
  wenn man die Aktionen in jedem Zustand so umbenennt, dass π(s) die erste ist; sie wird gegen Theorem 2 getestet.
  R = 0 und jede Konstante erfüllen die Ungleichungen für jede Politik (Bemerkung der Quelle).
* **Abschnitt 3.2** (Heuristik): maximiere die Summe der Ränder (Q des Experten minus Q der zweitbesten Aktion) minus λ · ‖R‖₁ unter |R_i| ≤ R_max (ein lineares Programm).

**Nicht aus der Quelle** sind die Mindestrand-Zielfunktion (kleinster Rand statt Summe der Ränder), die Alternation für ungesehene Zustände (Regel A) und die erzwungene
Vervollständigung (Regel E): Sie sind eigene Varianten dieser Demo. Die Quelle behandelt die ganze Politik (Abschnitt 3); Demonstrationen aus Läufen (Abschnitt 5) wurden nicht gelesen.

Alle Gleichstände (auch in Q*) gelten innerhalb der Toleranz TOL = 1e-6, gleich der Gleichstandstoleranz des Experten."""

import numpy as np
from scipy.optimize import linprog

import bewertung as B
import rsz_constants as C
from experte import GAMMA
from rsz_rng import SplitMix64

TOL = 1e-6                     # Rundungstoleranz, gleich experte.GLEICHSTAND; der LP-Löser (HiGHS) hält Nebenbedingungen nur auf etwa 1e-7
R_MAX = 1.0                    # |R_i| <= R_max (Abschnitt 3.2 der Quelle)


# --- Belohnungen und ihre Politik --------------------------------------------------------------------------------------------------------------

def wahre_belohnung(lab) -> np.ndarray:
    """−1 in jedem Zustand außer dem Ziel, 0 im Ziel. Gleiche optimale Politik wie die Belohnung des Vehikels (−1 je Schritt, +9 bei Ankunft): beide sind eine wachsende
    affine Funktion von E[γ^τ] (τ = Ankunftszeit); siehe README."""
    r = -np.ones(lab.n_zustaende)
    r[lab.ziel] = 0.0
    return r


def nur_ziel(lab) -> np.ndarray:
    r = np.zeros(lab.n_zustaende)
    r[lab.ziel] = 1.0
    return r


def optimal_q(P: np.ndarray, Rs: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Exaktes Q*(s, a) = R(s) + γ Σ_t P(s, a, t) V*(t) durch Politikiteration (Gleichstände behalten die aktuelle Aktion, damit sie terminiert)."""
    S = P.shape[0]
    pi = np.zeros(S, dtype=int)
    for _ in range(500):
        Ppi = P[np.arange(S), pi]
        V = np.linalg.solve(np.eye(S) - gamma * Ppi, Rs)
        Q = Rs[:, None] + gamma * (P @ V)
        besser = Q.max(axis=1) > Q[np.arange(S), pi] + TOL
        if not besser.any():
            return Q
        pi = np.where(besser, Q.argmax(axis=1), pi)
    raise RuntimeError("Politikiteration terminiert nicht")


def gierig(Q: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Gierige Aktion je Zustand; Gleichstand (innerhalb tol) geht an den kleinsten Aktionsindex wie beim Experten."""
    return (Q >= Q.max(axis=1, keepdims=True) - tol).argmax(axis=1)


def gierig_klebrig(Q: np.ndarray, alt: np.ndarray, tol: float = TOL) -> np.ndarray:
    """Wie `gierig`, aber bei Gleichstand bleibt die bisherige Aktion `alt`."""
    gut = Q >= Q.max(axis=1, keepdims=True) - tol
    neu = gut.argmax(axis=1)
    bleibt = gut[np.arange(len(alt)), alt]
    return np.where(bleibt, alt, neu)


def politik_aus_belohnung(lab, Rs: np.ndarray) -> np.ndarray:
    """Aktionsindex je Zustand der gierigen Politik zu Q*(R), Gleichstand zum kleinsten Index."""
    return gierig(optimal_q(lab.P, Rs))


def erklaert(lab, Rs: np.ndarray, paare, tol: float = TOL) -> bool:
    """Wahr, wenn in jedem Paar (Zustand, Aktion) die Aktion für die Belohnung Rs optimal ist (Theorem 2, Prüfung mit Q*)."""
    Q = optimal_q(lab.P, Rs)
    return all(Q[s, a] >= Q[s].max() - tol for s, a in paare)


# --- Theorem 3 ---------------------------------------------------------------------------------------------------------------------------------

def thm3_zeilen(P: np.ndarray, pi: np.ndarray, gamma: float = GAMMA) -> list:
    """Matrizen M_a = (P_π − P_a)(I − γ P_π)⁻¹, eine je Aktion a; Zeile s gehört zum Zustand s (P_π: Übergänge der Aktion π(s) im Zustand s).
    M_a · R ⪰ 0 für alle a heißt (Theorem 3, zustandsweise): π ist optimal für R."""
    S = P.shape[0]
    Ppi = P[np.arange(S), pi]
    M = np.linalg.inv(np.eye(S) - gamma * Ppi)
    return [(Ppi - P[:, a, :]) @ M for a in range(P.shape[1])]


def thm3_erfuellt(P: np.ndarray, pi: np.ndarray, Rs: np.ndarray, gamma: float = GAMMA, tol: float = TOL) -> bool:
    return all((Ma @ Rs >= -tol).all() for Ma in thm3_zeilen(P, pi, gamma))


# --- Das lineare Programm ---------------------------------------------------------------------------------------------------------------------

def lp_loese(lab, pi: np.ndarray, zeilen_zustaende, rand_zustaende, ziel_fn, lam: float, rmax: float = R_MAX, methode: str = "highs"):
    """Eine LP-Runde. Zeilen (Theorem 3) für alle Zustände in `zeilen_zustaende` (dort ist die Politik pi vorgegeben); Ränder t_s nur für `rand_zustaende`.
    ziel_fn = "rand": maximiere die Summe der Ränder minus λ · ‖R‖₁ (Ng und Russell 2000, Abschnitt 3.2, mit |R| ≤ rmax);
    ziel_fn = "mind": maximiere den KLEINSTEN Rand minus λ · ‖R‖₁ (eigene Variante: erzwingt strikte Ungleichungen, wo das möglich ist);
    ziel_fn = Vektor c: maximiere c · R (für die zufälligen erklärenden Belohnungen). Rückgabe: R oder None (LP nicht lösbar)."""
    S = lab.n_zustaende
    Ms = thm3_zeilen(lab.P, pi)
    rs = [s for s in rand_zustaende if s != lab.ziel]
    wort = isinstance(ziel_fn, str)
    mind = wort and ziel_fn == "mind"
    k = 1 if mind else len(rs)
    pos = {s: (0 if mind else j) for j, s in enumerate(rs)}
    n = 2 * S + k
    c = np.zeros(n)
    if wort:
        c[S:2 * S] = lam
        c[2 * S:] = -1.0
    else:
        c[:S] = -np.asarray(ziel_fn)
    A, b = [], []
    for i in range(S):
        z = np.zeros(n); z[i] = 1; z[S + i] = -1; A.append(z); b.append(0.0)       # R − u ≤ 0
        z = np.zeros(n); z[i] = -1; z[S + i] = -1; A.append(z); b.append(0.0)      # −R − u ≤ 0
    for s in zeilen_zustaende:
        if s == lab.ziel:
            continue
        for a in range(lab.P.shape[1]):
            if a == pi[s]:
                continue
            row = Ms[a][s]
            if not row.any():
                continue
            z = np.zeros(n); z[:S] = -row
            if wort and s in pos:
                z[2 * S + pos[s]] = 1.0                                              # t_s − row·R ≤ 0
            A.append(z); b.append(0.0)
    bounds = [(-rmax, rmax)] * S + [(0, rmax)] * S + [(0, None)] * k
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method=methode)
    if res.status != 0:
        return None
    if wort and lam == 0.0:
        return _gleichstand_aufloesen(c, np.array(A), np.array(b), bounds, res, S, n, methode)
    return res.x[:S]


GLEICHSTAND = "zufall"          # Auswahl unter den fast optimalen Belohnungen bei λ = 0 (Probe: "zufall" oder "l1")
GLEICHSTAND_SEED = 4_000_000    # Zufalls-Seed der festen Gewichte (rsz_rng.SplitMix64, auf jeder Plattform dieselbe Folge)
GLEICHSTAND_ABSTAND = 1e-3      # so viel (relativ zu max(1, |Zielwert|)) darf der Zielwert der ersten Stufe in der zweiten sinken; weit über der Toleranz 1e-7 des Lösers


def _gleichstand_aufloesen(c, A, b, bounds, stufe1, S: int, n: int, methode: str) -> np.ndarray:
    """Bei λ = 0 hat das LP viele (fast) optimale Belohnungen, und die Menge der exakt optimalen ist so dünn, dass schon die Löser-Toleranz 1e-7 entscheidet, welche Ecke der Löser
    nennt (gemessen: HiGHS-Simplex und Innere Punkte, scipy-Versionen und Plattformen nennen verschiedene Ecken mit stark verschiedenem Regret). Zweite Stufe, die davon nicht abhängt:
    Der Zielwert der ersten Stufe darf um GLEICHSTAND_ABSTAND (relativ) sinken, und unter diesen fast optimalen Belohnungen gewinnt die mit dem kleinsten festen Gewicht w · R
    (w feste Zufallsgewichte aus dem eigenen Generator, also eine feste, aber beliebige Wahl: „keine Vorliebe“). Bei „l1“ gewinnt stattdessen die kleinste Summe |R| (Grenzwert λ → 0+)."""
    A2 = np.vstack([A, c[None, :]])
    b2 = np.append(b, stufe1.fun + GLEICHSTAND_ABSTAND * max(1.0, abs(stufe1.fun)))
    c2 = np.zeros(n)
    if GLEICHSTAND == "l1":
        c2[S:2 * S] = 1.0
    else:
        g = SplitMix64(GLEICHSTAND_SEED)
        c2[:S] = [g.random() - 0.5 for _ in range(S)]
    res = linprog(c2, A_ub=A2, b_ub=b2, bounds=bounds, method=methode)
    return (res.x if res.status == 0 else stufe1.x)[:S]


# --- Die Regeln ---------------------------------------------------------------------------------------------------------------------------------

def rueckschluss_ganze_politik(lab, paare, ziel_fn: str, lam: float, methode: str = "highs"):
    """Die ganze Politik ist bekannt (Abschnitt 3 der Quelle im engen Sinn): ein LP mit den Zeilen und Rändern aller Zustände. Rückgabe (R, Runden = 1, erklärt?)."""
    S = lab.n_zustaende
    pi = np.zeros(S, dtype=int)
    for s, a in paare:
        pi[s] = a
    gesehen = sorted({s for s, _a in paare})
    Rs = lp_loese(lab, pi, gesehen, gesehen, ziel_fn, lam, methode=methode)
    if Rs is None:
        return None, 1, False
    return Rs, 1, erklaert(lab, Rs, paare)


def rueckschluss_alternation(lab, paare, ziel_fn, lam: float, max_runden: int = C.MAX_RUNDEN, methode: str = "highs"):
    """Regel A (eigene Alternation, nicht aus der Quelle): Zeilen und Ränder nur in gesehenen Zuständen; die Politik in ungesehenen Zuständen ist jeweils gierig zur letzten Belohnung
    (Start R = 0). Hört auf, sobald die Paare für die neue Belohnung optimal sind (Prüfung mit Q*), sonst nach max_runden. Rückgabe (R, Runden, erklärt?)."""
    aktion = {s: a for s, a in paare}
    gesehen = sorted(aktion)
    Rs = np.zeros(lab.n_zustaende)
    for runde in range(1, max_runden + 1):
        pi = gierig(optimal_q(lab.P, Rs))
        for s, a in aktion.items():
            pi[s] = a
        neu = lp_loese(lab, pi, gesehen, gesehen, ziel_fn, lam, methode=methode)
        if neu is None:
            return None, runde, False
        Rs = neu
        if erklaert(lab, Rs, paare):
            return Rs, runde, True
    return Rs, max_runden, False


def rueckschluss_erzwungen(lab, paare, ziel_fn, lam: float, voll_runden: int = 3, methode: str = "highs"):
    """Regel E (eigene Variante, nicht aus der Quelle). Runde 1: Vervollständigung der Politik in ungesehenen Zuständen = Aktion 0 (Norden); Zeilen und Ränder nur in gesehenen Zuständen.
    Runden 2 bis 1 + voll_runden: Vervollständigung = gierig (klebrig) zur letzten Belohnung, Zeilen in ALLEN Zuständen (die Vervollständigung ist für die neue Belohnung optimal,
    damit sind die Paare für sie optimal), Ränder nur in gesehenen Zuständen. Rückgabe (R, Runden, erklärt?)."""
    S = lab.n_zustaende
    aktion = {s: a for s, a in paare}
    gesehen = sorted(aktion)
    alle = [s for s in range(S) if s != lab.ziel]
    pi = np.zeros(S, dtype=int)
    for s, a in aktion.items():
        pi[s] = a
    Rs = lp_loese(lab, pi, gesehen, gesehen, ziel_fn, lam, methode=methode)
    if Rs is None:
        return None, 1, False
    for _runde in range(2, 2 + voll_runden):
        pi = gierig_klebrig(optimal_q(lab.P, Rs), pi)
        for s, a in aktion.items():
            pi[s] = a
        neu = lp_loese(lab, pi, alle, gesehen, ziel_fn, lam, methode=methode)
        if neu is None:
            break
        Rs = neu
    return Rs, 1 + voll_runden, erklaert(lab, Rs, paare)


def rueckschluss(lab, paare, regel: int, lam: float, methode: str = "highs"):
    """Die Regel mit dem Index `regel` (C.REGEL_NAMEN): 0 A Mindestrand, 1 A Randsumme, 2 E Mindestrand. Rückgabe (R, Runden, erklärt?)."""
    art = C.REGEL_ART[regel]
    if C.REGEL_VERFAHREN[regel] == "alternation":
        return rueckschluss_alternation(lab, paare, art, lam, methode=methode)
    return rueckschluss_erzwungen(lab, paare, art, lam, methode=methode)


def zufaellig_erklaerend(lab, paare, ziel: np.ndarray, methode: str = "highs"):
    """Eine erklärende Belohnung, die eine zufällige lineare Zielfunktion maximiert (Vervollständigung wie Regel E, λ = 0). Eine Ecke von Kegel ∩ [−1, 1]^S für die gewählte Vervollständigung, KEINE Gleichverteilung über alle erklärenden Belohnungen."""
    return rueckschluss_erzwungen(lab, paare, ziel, 0.0, methode=methode)


# --- Bewertung der Politik zu einer Belohnung ---------------------------------------------------------------------------------------------------

def bewerte_politik(inst, politik_idx: np.ndarray) -> B.Bewertung:
    """Regret der deterministischen Politik gegen den Experten (exakt, wie in den Stücken 1 bis 4)."""
    S = inst.lab.n_zustaende
    pol = np.zeros((S, 4))
    pol[np.arange(S), politik_idx] = 1.0
    return B.bewerte(inst.lab, pol, inst.aktion, inst.experte, inst.T)


def bewerte_belohnung(inst, Rs: np.ndarray) -> B.Bewertung:
    return bewerte_politik(inst, politik_aus_belohnung(inst.lab, Rs))

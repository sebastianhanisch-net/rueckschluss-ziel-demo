"""Jede Zahl der README (DEMO-PLAYBOOK §4): hier nachgerechnet über dieselben Funktionen wie in der App.

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), Mittel des Regrets über die Labyrinthe, die ersten N Läufe des Experten,
N = 1, 3, 8, 21, 55, λ = 0,001; „Ausfall“ = Regret über 5. Neue Labyrinthe zur Gegenprobe: Seeds 200000 bis 200039 (nicht zum Einstellen von λ und Regel benutzt).
Regeln: A Mind = Alternation mit Mindestrand (Hauptregel), A Summe = Alternation mit der Randsumme (Abschnitt 3.2 der Quelle), E Mind = erzwungene Vervollständigung mit Mindestrand."""

import numpy as np
import pytest

import bewertung as B
import rsz_algorithm as A
import rsz_constants as C
import rsz_evaluation as ev
import rsz_welt as W
import messjobs as mj
from rsz_rng import SplitMix64

Z = ev.zahl
SETS = {100000: C.SWEEP_SEEDS, 200000: C.PRUEF_SEEDS}
MIND, SUMME, ERZWUNGEN = 0, 1, 2


_FUTURES = {}
LAMS = (0.0, 0.001, 0.01, 0.1)
LAMS_ZWISCHEN = (1e-4, 0.003, 0.03)                                      # Werte zwischen den Gitterpunkten, für die Grenzen des λ-Fensters
# alle Reihen, die die Tests brauchen, werden gleich zu Beginn auf mehrere Prozesse verteilt (tests/messjobs.py)
KURVEN = ([(10, r, 0.001, 100000, C.NS) for r in (MIND, SUMME, ERZWUNGEN)] + [(0, r, 0.001, 100000, (1,)) for r in (MIND, SUMME)] + [(20, MIND, 0.001, 100000, C.NS)]
          + [(10, MIND, lam, 100000, (1, 8, 21)) for lam in (0.0, 0.01, 0.1)]
          + [(10, r, 0.001, 200000, C.NS) for r in (MIND, SUMME)] + [(0, r, 0.001, 200000, (1,)) for r in (MIND, SUMME)] + [(10, MIND, lam, 200000, (1, 8, 21)) for lam in LAMS]
          + [(20, MIND, 0.001, 200000, C.NS)]
          + [(10, MIND, lam, basis, (1, 8, 21)) for lam in LAMS_ZWISCHEN for basis in (100000, 200000)])
GLEICHSTAENDE = ((100000, "l1", 0), (200000, "l1", 0), (100000, "zufall", 5_000_000), (100000, "zufall", 6_000_000))      # Gegenproben zur Auswahl bei λ = 0 (Voreinstellung: Zufallsgewichte mit Seed 4_000_000)
GANZ = tuple((rut, art, lam) for rut, art, lam in ((0, "rand", 1e-3), (0, "mind", 1e-3), (0, "mind", 0.0), (10, "rand", 1e-3), (10, "mind", 1e-3), (10, "mind", 0.0)))


def _start_kurve(rutschen, regel, lam, basis, ns):
    schluessel = ("kurve", rutschen, regel, lam, basis, ns)
    if schluessel not in _FUTURES:
        _FUTURES[schluessel] = [mj.pool().submit(mj.kurve_labyrinth, rutschen, seed, regel, lam, ns) for seed in SETS[basis]]
    return schluessel


def _start_gleichstand(basis, modus, gleichstand_seed):
    """λ = 0 mit anderer Auswahl unter den fast optimalen Belohnungen (A Mind, Rutschen 10 %, N = 1 / 8 / 21), je Labyrinth ein Auftrag."""
    schluessel = ("gleichstand", basis, modus, gleichstand_seed)
    if schluessel not in _FUTURES:
        _FUTURES[schluessel] = [mj.pool().submit(mj.kurve_labyrinth_gleichstand, 10, seed, MIND, 0.0, (1, 8, 21), modus, gleichstand_seed) for seed in SETS[basis]]
    return schluessel


def kurve_gleichstand(basis, modus, gleichstand_seed):
    schluessel = _start_gleichstand(basis, modus, gleichstand_seed)
    return ev.kurve([f.result() for f in _FUTURES[schluessel]], (1, 8, 21))


def kurve(rutschen, regel, lam=0.001, basis=100000, ns=C.NS):
    schluessel = _start_kurve(rutschen, regel, lam, basis, ns)
    ergebnis = ("fertig",) + schluessel
    if ergebnis not in _FUTURES:
        _FUTURES[ergebnis] = ev.kurve([f.result() for f in _FUTURES[schluessel]], ns)
    return _FUTURES[ergebnis]


def _future(*schluessel_und_auftrag):
    schluessel, funktion, *argumente = schluessel_und_auftrag
    if schluessel not in _FUTURES:
        _FUTURES[schluessel] = mj.pool().submit(funktion, *argumente)
    return _FUTURES[schluessel]


@pytest.fixture(scope="module", autouse=True)
def vorab_verteilen():
    for spec in KURVEN:
        _start_kurve(*spec)
    for spec in GANZ:
        _future(("ganz",) + spec, mj.ganze_politik, *spec)
    for spec in GLEICHSTAENDE:
        _start_gleichstand(*spec)
    for n in (1, 8, 21):
        _future(("zufall", n), mj.zufall, 10, n)
    for regel in (MIND, SUMME):
        for seed in C.SWEEP_SEEDS:
            _future(("solver", regel, seed), mj.solver_labyrinth, seed, regel)
    yield


def reihe(z, schluessel):
    return " ".join(Z(x[schluessel]) for x in z)


def zaehlungen(z, schluessel):
    return [x[schluessel] for x in z]


# --- Kernbefund: R = 0, wahre Belohnung, nur Ziel ----------------------------------------------------------------------------------------------

def test_belohnung_null_hat_in_jedem_labyrinth_einen_ausfall_und_die_wahre_belohnung_nie():
    for rutschen, regret in ((0, "71,80"), (10, "69,62"), (20, "66,58")):
        paare = ev.feste_instanzen(10, 22, rutschen)
        r = ev.null_belohnung(paare)
        assert (Z(r["regret"]), r["ausfall"], r["labyrinthe"]) == (regret, 40, 40), rutschen
        gleich, regrets_wahr, regrets_ziel = 0, [], []
        for _seed, inst in paare:
            lab = inst.lab
            maske = np.arange(lab.n_zustaende) != lab.ziel
            pw = A.politik_aus_belohnung(lab, A.wahre_belohnung(lab))
            gleich += int((pw[maske] == inst.aktion[maske]).all())
            regrets_wahr.append(A.bewerte_politik(inst, pw).regret)
            regrets_ziel.append(A.bewerte_belohnung(inst, A.nur_ziel(lab)).regret)
        assert gleich == 40 and max(abs(x) for x in regrets_wahr) < 1e-9 and max(abs(x) for x in regrets_ziel) < 1e-9, rutschen


# --- Mehrdeutigkeit: wie groß ist die Menge der erklärenden Belohnungen? -----------------------------------------------------------------------------

def _gleichverteilt(seed, n, dim):
    """Gleichverteilt in [0, 1), (dim, n): dieselbe Folge wie `SplitMix64(seed).random()` (der Strom ist zählerbasiert), vektorisiert; Reihenfolge Zeile für Zeile."""
    k = np.arange(1, n * dim + 1, dtype=np.uint64)
    z = np.uint64(seed & ((1 << 64) - 1)) + k * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) / float(1 << 53)).reshape(n, dim).T


def test_der_vektorisierte_zufallsstrom_ist_der_von_splitmix64():
    rng = SplitMix64(12345)
    folge = [rng.random() for _ in range(2 * 7)]
    assert np.array_equal(_gleichverteilt(12345, 2, 7).T.reshape(-1), np.array(folge))


def _anteil_erklaerend(inst, n_ziehungen, seed):
    lab = inst.lab
    S = lab.n_zustaende
    zeilen = np.vstack([M[[s for s in range(S) if s != lab.ziel]] for M in A.thm3_zeilen(lab.P, inst.aktion)])
    zeilen = zeilen[(zeilen != 0).any(axis=1)]
    gut, gesamt, block = 0, 0, 50_000
    for i in range(n_ziehungen // block):
        R = 2.0 * _gleichverteilt(seed + 1000 * i, block, S) - 1.0
        gut += int(((zeilen @ R) >= -A.TOL).all(axis=0).sum())
        gesamt += block
    return gut, gesamt, zeilen.shape[0]


def test_anteil_gleichverteilter_belohnungen_die_den_ganzen_experten_erklaeren():
    klein = W.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 0)
    gut, n, zeilen = _anteil_erklaerend(klein, 300_000, 1)
    assert (gut, n, zeilen) == (39813, 300_000, 18)
    klein10 = W.baue_labyrinth(C.KLEIN_GROESSE, C.KLEIN_REGAL, C.KLEIN_SEED, 10)
    gut10, n10, zeilen10 = _anteil_erklaerend(klein10, 300_000, 1)
    assert (gut10, n10, zeilen10) == (41326, 300_000, 18)
    for seed, s_erwartet in ((100000, 73), (100001, 79), (100002, 84)):
        inst = W.baue_labyrinth(10, 22, seed, 10)
        g, m, _z = _anteil_erklaerend(inst, 200_000, 1)
        assert inst.lab.n_zustaende == s_erwartet and (g, m) == (0, 200_000)


# --- Hauptmessung: Rückschluss aus N Läufen gegen Verhaltensklonen -----------------------------------------------------------------------------

def test_teilwissen_rutschen_10_verhaltensklonen_und_die_drei_regeln():
    mind, summe, erzw = kurve(10, MIND), kurve(10, SUMME), kurve(10, ERZWUNGEN)
    assert reihe(mind, "klonen") == "11,16 5,08 3,00 1,22 0,35" and zaehlungen(mind, "klonen_ausfall") == [38, 16, 3, 0, 0]
    assert reihe(mind, "rueck") == "3,76 0,72 0,97 0,58 0,22" and zaehlungen(mind, "rueck_ausfall") == [6, 2, 4, 1, 0] and zaehlungen(mind, "erklaert") == [40, 38, 39, 39, 39]
    assert zaehlungen(mind, "einstufung") == ["besser", "besser", "besser", "besser", "gleichauf"]
    assert reihe(summe, "rueck") == "7,46 7,10 13,23 8,46 7,97" and zaehlungen(summe, "rueck_ausfall") == [8, 6, 9, 6, 6] and zaehlungen(summe, "erklaert") == [29, 29, 28, 28, 27]
    assert zaehlungen(summe, "einstufung") == ["gleichauf", "gleichauf", "schlechter", "schlechter", "schlechter"]
    assert reihe(erzw, "rueck") == "20,76 10,80 15,05 7,37 2,59" and zaehlungen(erzw, "rueck_ausfall") == [33, 24, 22, 6, 1] and zaehlungen(erzw, "erklaert") == [40] * 5
    assert zaehlungen(erzw, "einstufung") == ["gleichauf", "schlechter", "schlechter", "schlechter", "schlechter"]


def test_teilwissen_ohne_rutschen_ein_lauf():
    for regel, regret, ausfall, erklaert in ((MIND, "0,05", 0, 36), (SUMME, "21,90", 12, 7), (ERZWUNGEN, "1,80", 1, 40)):
        z = kurve(0, regel, ns=(1,))
        assert (Z(z[0]["klonen"]), z[0]["klonen_ausfall"]) == ("0,00", 0)
        assert (Z(z[0]["rueck"]), z[0]["rueck_ausfall"], z[0]["erklaert"]) == (regret, ausfall, erklaert), regel


def test_teilwissen_rutschen_20_mindestrand():
    z = kurve(20, MIND)
    assert reihe(z, "klonen") == "19,31 7,85 3,64 1,07 0,36" and zaehlungen(z, "klonen_ausfall") == [40, 32, 8, 0, 0]
    assert reihe(z, "rueck") == "8,38 1,47 1,40 0,45 0,13" and zaehlungen(z, "rueck_ausfall") == [12, 5, 4, 1, 0]
    assert zaehlungen(z, "einstufung") == ["besser", "besser", "besser", "besser", "besser"]


def test_das_lambda_fenster_der_regel_a_mindestrand():
    erwartet = {0.0: ("68,12 69,63 69,39", [40, 40, 40], [1, 0, 0]), 0.001: ("3,76 0,97 0,58", [6, 4, 1], [40, 39, 39]),
                0.01: ("5,60 2,07 0,16", [8, 2, 0], [37, 39, 38]), 0.1: ("27,81 48,83 59,23", [16, 28, 34], [40, 40, 40])}
    for lam, (regrets, ausfaelle, erklaert) in erwartet.items():
        z = kurve(10, MIND, lam=lam, ns=(1, 8, 21))
        assert reihe(z, "rueck") == regrets and zaehlungen(z, "rueck_ausfall") == ausfaelle and zaehlungen(z, "erklaert") == erklaert, lam


# --- Gegenprobe an neuen Labyrinthen (Seeds 200000 bis 200039) ---------------------------------------------------------------------------------

def test_gegenprobe_neue_labyrinthe_rutschen_10():
    mind, summe = kurve(10, MIND, basis=200000), kurve(10, SUMME, basis=200000)
    assert reihe(mind, "klonen") == "15,55 5,18 3,32 1,10 0,29" and zaehlungen(mind, "klonen_ausfall") == [38, 18, 6, 0, 0]
    assert reihe(mind, "rueck") == "2,54 0,84 0,89 0,38 0,16" and zaehlungen(mind, "rueck_ausfall") == [4, 1, 3, 0, 0] and zaehlungen(mind, "erklaert") == [39, 39, 39, 39, 40]
    assert zaehlungen(mind, "einstufung") == ["besser", "besser", "besser", "besser", "gleichauf"]
    assert reihe(summe, "rueck") == "13,86 15,29 11,18 4,56 4,14" and zaehlungen(summe, "rueck_ausfall") == [10, 11, 7, 4, 3] and zaehlungen(summe, "erklaert") == [23, 23, 27, 30, 32]
    assert zaehlungen(summe, "einstufung") == ["gleichauf", "schlechter", "schlechter", "schlechter", "schlechter"]


def test_gegenprobe_neue_labyrinthe_ohne_rutschen_und_lambda_fenster():
    for regel, regret, ausfall, erklaert in ((MIND, "0,00", 0, 36), (SUMME, "25,30", 14, 10)):
        z = kurve(0, regel, basis=200000, ns=(1,))
        assert (Z(z[0]["klonen"]), Z(z[0]["rueck"]), z[0]["rueck_ausfall"], z[0]["erklaert"]) == ("0,00", regret, ausfall, erklaert), regel
    erwartet = {0.0: ("66,93 68,02 66,10", [39, 39, 38]), 0.001: ("2,54 0,89 0,38", [4, 3, 0]), 0.01: ("5,13 0,65 0,18", [5, 2, 0]), 0.1: ("22,29 49,07 54,26", [15, 28, 31])}
    for lam, (regrets, ausfaelle) in erwartet.items():
        z = kurve(10, MIND, lam=lam, basis=200000, ns=(1, 8, 21))
        assert reihe(z, "rueck") == regrets and zaehlungen(z, "rueck_ausfall") == ausfaelle, lam


def test_gegenprobe_neue_labyrinthe_rutschen_20():
    z = kurve(20, MIND, basis=200000)
    assert reihe(z, "klonen") == "23,20 8,48 3,81 1,21 0,33" and zaehlungen(z, "klonen_ausfall") == [40, 37, 7, 0, 0]
    assert reihe(z, "rueck") == "6,48 1,84 0,92 0,48 0,12" and zaehlungen(z, "rueck_ausfall") == [10, 4, 1, 0, 0] and zaehlungen(z, "erklaert") == [37, 39, 38, 39, 39]
    assert zaehlungen(z, "einstufung") == ["besser"] * 5


def test_lambda_zwischen_den_gitterpunkten_die_grenzen_des_fensters_sind_unscharf():
    """Zusatzwerte (A Mind, Rutschen 10 %, N = 1 / 8 / 21): Regret und Ausfälle für die Seeds 100000er und 200000er, dazu die Einstufung gegen das Verhaltensklonen."""
    erwartet = {(1e-4, 100000): ("4,46 6,05 3,18", [11, 6, 4], ["besser", "schlechter", "schlechter"]), (1e-4, 200000): ("6,89 1,49 2,10", [6, 3, 1], ["besser", "besser", "gleichauf"]),
                (0.003, 100000): ("5,73 0,37 0,22", [9, 1, 0], ["gleichauf", "besser", "besser"]), (0.003, 200000): ("4,29 0,42 0,28", [4, 0, 0], ["besser"] * 3),
                (0.03, 100000): ("3,08 0,06 1,86", [7, 0, 1], ["besser", "besser", "gleichauf"]), (0.03, 200000): ("6,21 0,42 0,16", [6, 1, 0], ["besser"] * 3)}
    for (lam, basis), (regrets, ausfaelle, stufen) in erwartet.items():
        z = kurve(10, MIND, lam=lam, basis=basis, ns=(1, 8, 21))
        assert reihe(z, "rueck") == regrets and zaehlungen(z, "rueck_ausfall") == ausfaelle and zaehlungen(z, "einstufung") == stufen, (lam, basis)


def test_lambda_null_haengt_an_der_auswahl_unter_den_fast_optimalen_belohnungen():
    """λ = 0 (A Mind, Rutschen 10 %, N = 1 / 8 / 21): ohne Strafe gibt es keine Vorliebe unter den (fast) gleich guten Belohnungen. Voreinstellung: feste Zufallsgewichte (Seed 4000000, Zeile oben im
    λ-Fenster); hier andere Gewichte (Seeds 5000000 und 6000000) und als Gegenstück die kleinste L1-Norm unter den fast optimalen (Grenzwert λ → 0+) in beiden Labyrinth-Mengen."""
    erwartet = {(100000, "zufall", 5_000_000): ("69,30 69,63 69,60", [40, 40, 40], ["schlechter"] * 3), (100000, "zufall", 6_000_000): ("67,88 67,84 64,62", [39, 39, 38], ["schlechter"] * 3),
                (100000, "l1", 0): ("4,11 2,50 3,99", [7, 3, 3], ["besser", "gleichauf", "schlechter"]), (200000, "l1", 0): ("2,68 1,51 0,36", [5, 5, 0], ["besser"] * 3)}
    for spec, (regrets, ausfaelle, stufen) in erwartet.items():
        z = kurve_gleichstand(*spec)
        assert reihe(z, "rueck") == regrets and zaehlungen(z, "rueck_ausfall") == ausfaelle and zaehlungen(z, "einstufung") == stufen, spec


def test_die_kernbotschaft_gegen_klonen_und_ausfaelle_bei_n_8_und_21():
    """Die Mittel liegen bei N = 1 bis 21 unter dem Klonen, die Randsumme schon bei N = 1 (7,46 gegen 11,16), nur nicht unter der Hälfte; bei N = 8 und 21 hat A Mind nicht weniger Ausfälle als das Klonen."""
    mind, summe, erzw = kurve(10, MIND), kurve(10, SUMME), kurve(10, ERZWUNGEN)
    assert summe[0]["rueck"] < summe[0]["klonen"] and summe[0]["einstufung"] == "gleichauf"
    assert all(mind[i]["rueck"] < mind[i]["klonen"] for i in range(4))
    assert all(summe[i]["rueck"] > summe[i]["klonen"] for i in range(1, 5)) and all(erzw[i]["rueck"] > erzw[i]["klonen"] for i in range(5))
    assert [mind[i]["rueck_ausfall"] >= mind[i]["klonen_ausfall"] for i in (2, 3)] == [True, True]


# --- Die ganze Politik als Eingabe -------------------------------------------------------------------------------------------------------------

def test_ganze_politik_als_eingabe():
    erwartet = {(0, "rand", 1e-3): ("66,40", 37, 0), (0, "mind", 1e-3): ("16,20", 9, 31), (0, "mind", 0.0): ("16,20", 9, 31),
                (10, "rand", 1e-3): ("0,39", 1, 9), (10, "mind", 1e-3): ("0,00", 0, 40), (10, "mind", 0.0): ("0,00", 0, 40)}
    for (rutschen, art, lam), (regret, ausfall, gleich) in erwartet.items():
        r = _future(("ganz", rutschen, art, lam), None).result()
        assert (Z(r["regret"]), r["ausfall"], r["gleich"], r["erklaert"]) == (regret, ausfall, gleich, 40), (rutschen, art, lam)
    r = _future(("ganz", 10, "rand", 1e-3), None).result()
    assert Z(r["maximum"]) == "15,23"


# --- Die Wahl unter erklärenden Belohnungen ----------------------------------------------------------------------------------------------------

def test_zufaellig_erklaerende_belohnungen_rutschen_10():
    erwartet = {1: ("63,26", "67,77", "70,18", 200), 8: ("53,94", "61,19", "70,13", 199), 21: ("45,43", "49,21", "69,95", 194)}
    for n, (mittel, median, maximum, ausfall) in erwartet.items():
        r = _future(("zufall", n), None).result()
        assert r["versuche"] == r["erklaert"] == 200 and (Z(r["regret"]), Z(r["median"]), Z(r["maximum"]), r["ausfall"]) == (mittel, median, maximum, ausfall), n


# --- Lösergegenprobe ---------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("regel,erklaert", ((MIND, 38), (SUMME, 29)))
def test_simplex_und_innere_punkte_geben_in_jedem_labyrinth_dieselbe_politik(regel, erklaert):
    """HiGHS-Simplex gegen HiGHS-Innere-Punkte, 40 Labyrinthe, Rutschen 10 %, N = 3, λ = 0,001: dieselbe Politik, derselbe Regret."""
    ergebnisse = [_future(("solver", regel, seed), None).result() for seed in C.SWEEP_SEEDS]
    gleich, ok_ds, ok_ipm = sum(g for g, _a, _b in ergebnisse), sum(a for _g, a, _b in ergebnisse), sum(b for _g, _a, b in ergebnisse)
    assert gleich == 40 and ok_ds == ok_ipm == erklaert


# --- Handbeispiel und Presets: siehe tests/test_algorithm.py und tests/test_presets.py ------------------------------------------------------------

def test_der_standardfall_gegen_die_bewertung_des_experten():
    a = ev.analysiere(ev.Settings())
    assert (Z(a.zeilen["rueck"].bew.regret), Z(a.klonen.regret), Z(a.zeilen["null"].bew.regret), Z(a.zeilen["zufall"].bew.regret)) == ("0,02", "6,68", "69,93", "60,62")
    assert a.zeilen["rueck"].runden == 4 and a.inst.lab.n_zustaende == 83 and len(a.paare) == 63
    assert B.AUSFALL_SCHWELLE == 5.0


def test_derselbe_seed_55_mit_acht_laeufen_und_mit_den_anderen_regeln():
    """Zahlen aus dem Abschnitt „Presets“ der README: dasselbe Labyrinth (Seed 55, Rutschen 10 %, λ = 0,001), 170 Paare auf 23 Feldern bei N = 8."""
    for regel, n, regret, klonen, runden, erklaert, paare, felder in ((0, 8, "0,02", "5,18", 3, True, 170, 23), (1, 8, "0,01", "5,18", 8, True, 170, 23),
                                                                       (2, 3, "3,46", "6,68", 4, True, 63, 19), (1, 3, "22,63", "6,68", 40, False, 63, 19)):
        a = ev.analysiere(ev.Settings(10, 22, 55, 10, n, regel, 1))
        r = a.zeilen["rueck"]
        assert (Z(r.bew.regret), Z(a.klonen.regret), r.runden, r.erklaert_q, len(a.paare), int(a.gesehen.sum())) == (regret, klonen, runden, erklaert, paare, felder), (regel, n)
        assert Z(a.zeilen["wahr"].bew.regret) == Z(a.zeilen["nur_ziel"].bew.regret) == "0,00" and Z(a.zeilen["null"].bew.regret) == "69,93"
    a = ev.analysiere(ev.Settings())
    assert (round(a.klonen.rueckgabe_experte, 2), round(a.zeilen["rueck"].bew.rueckgabe_lerner, 2), round(a.zeilen["rueck"].bew.pfadtreffer, 3)) == (-10.07, -10.09, 0.980)

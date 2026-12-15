"""Verdikte (reine Funktionen): jeder Zweig, mit synthetischen Zeilen, damit die Einstufungsregel (D3) und die Aussagen genau getestet sind."""

import pytest

import bewertung as B
import rsz_constants as C
import rsz_evaluation as ev


def test_einstufung_schwellen_und_grenzen():
    assert ev.einstufung(1.0, 4.0) == "besser" and ev.einstufung(1.99, 4.0) == "besser"
    assert ev.einstufung(2.0, 4.0) == "gleichauf"                          # genau die Hälfte zählt noch nicht als besser
    assert ev.einstufung(8.0, 4.0) == "gleichauf"                          # genau das Doppelte zählt noch nicht als schlechter
    assert ev.einstufung(8.01, 4.0) == "schlechter" and ev.einstufung(40.0, 4.0) == "schlechter"
    assert ev.einstufung(0.0, 0.0) == "gleichauf" and ev.einstufung(1e-12, 0.0) == "gleichauf"      # beide praktisch 0
    assert ev.einstufung(0.0, 1.0) == "besser" and ev.einstufung(0.5, 0.0) == "schlechter"
    assert C.BESSER_FAKTOR == 0.5 and C.SCHLECHTER_FAKTOR == 2.0


def _zeilen(klonen, rueck, kausfall=None, rausfall=None, n=40):
    kausfall = kausfall or [0] * len(klonen)
    rausfall = rausfall or [0] * len(klonen)
    return [{"n": k, "labyrinthe": n, "klonen": a, "klonen_ausfall": ka, "rueck": b, "rueck_ausfall": ra, "erklaert": n, "runden": 2.0, "einstufung": ev.einstufung(b, a)}
            for k, a, b, ka, ra in zip(C.NS, klonen, rueck, kausfall, rausfall)]


def test_verdict_kurve_je_art_mit_zahlen_im_text():
    art, text = ev.verdict_kurve("A · Mindestrand", 10, _zeilen([11.16, 5.08, 3.0, 1.22, 0.35], [3.76, 0.72, 0.97, 0.58, 0.22], [38, 16, 3, 0, 0], [6, 2, 4, 1, 0]))
    assert art == "info" and "3,76" in text and "11,16" in text and "0,22" in text and "0,35" in text and "6 → 0 gegen 38 → 0 von 40" in text
    assert "N = 1: besser" in text and "N = 21: besser" in text and "N = 55: gleichauf" in text and "wechselt mit N: besser in 4, schlechter in 0 von 5" in text
    art, text = ev.verdict_kurve("A · Mindestrand", 10, _zeilen([10.0] * 5, [1.0] * 5))
    assert art == "success" and "in jedem gezeigten N vorn" in text
    art, text = ev.verdict_kurve("A · Randsumme (Quelle)", 10, _zeilen([1.0] * 5, [5.0] * 5))
    assert art == "warning" and "hinter dem Verhaltensklonen" in text
    art, text = ev.verdict_kurve("A · Randsumme (Quelle)", 10, _zeilen([4.0] * 5, [5.0] * 5))
    assert art == "info" and "Kein gezeigtes N zeigt einen Unterschied" in text
    art, text = ev.verdict_kurve("A · Mindestrand", 0, _zeilen([0.0] * 5, [0.0] * 5))
    assert art == "info" and "nichts zu vergleichen" in text and "Rutschen 0 %" in text
    art, text = ev.verdict_kurve("E · Mindestrand, erzwungen", 10, _zeilen([4.0, 4.0, 4.0, 4.0, 4.0], [9.0, 1.0, 4.0, 4.0, 4.0]))
    assert art == "info" and "besser in 1, schlechter in 1 von 5" in text


def _analyse(regret_rueck, klonen, erklaert=True, lp_ok=True):
    zeile = ev.BelohnungsZeile("rueck", "x", None, None, B.Bewertung(4.0, 4.0 - regret_rueck, regret_rueck, 1.0, 0.0), erklaert, erklaert, False, 4)
    return ev.Analyse(None, [], [], None, B.Bewertung(4.0, 4.0 - klonen, klonen, 1.0, 0.0), {"rueck": zeile}, True, lp_ok)


def test_verdict_einzeln_alle_zweige():
    art, text = ev.verdict_einzeln("A · Mindestrand", _analyse(0.02, 6.68), 3)
    assert art == "success" and "Regret 0,02" in text and "6,68" in text and "3 Läufe des Experten" in text and "unter der Hälfte" in text and "nur für dieses Labyrinth" in text
    art, text = ev.verdict_einzeln("A · Mindestrand", _analyse(0.0, 0.0), 1)
    assert art == "success" and "1 Lauf des Experten" in text and "dieselbe Rückgabe wie der Experte" in text
    art, text = ev.verdict_einzeln("E · Mindestrand, erzwungen", _analyse(20.0, 6.0), 8)
    assert art == "warning" and "über dem Doppelten" in text and "Erklären heißt nicht" in text
    art, text = ev.verdict_einzeln("E · Mindestrand, erzwungen", _analyse(7.0, 6.0), 8)
    assert art == "info" and "gleichauf" in text and "zwischen der Hälfte und dem Doppelten" in text
    art, text = ev.verdict_einzeln("A · Randsumme (Quelle)", _analyse(22.63, 6.68, erklaert=False), 3)
    assert art == "warning" and "erklärt die Läufe nicht" in text and "22,63" in text and "40 Runden" in text
    art, text = ev.verdict_einzeln("A · Mindestrand", _analyse(0.0, 0.0, lp_ok=False), 3)
    assert art == "warning" and "nicht lösbar" in text and "R = 0" in text
    assert ev.verdict_einzeln("A · Mindestrand", _analyse(3.0, 0.0), 3)[0] == "warning"      # Klonen 0, Rückschluss > 0: schlechter


def test_zahlen_im_deutschen_format_und_reihe_text():
    assert ev.zahl(3.14159) == "3,14" and ev.zahl(0.0) == "0,00" and ev.prozent(0.056) == "5,6 %" and ev.lam_text(0.001) == "0,001" and ev.lam_text(0.0) == "0,0"
    assert ev.reihe_text(_zeilen([1.0, 2.0, 3.0, 4.0, 5.0], [0.0] * 5), "klonen") == "1,00 → 2,00 → 3,00 → 4,00 → 5,00"
    assert ev.reihe_text([{"n": 1, "klonen": 2.0}], "klonen") == "2,00"
    assert ev.laeufe_text(1) == "1 Lauf des Experten" and ev.laeufe_text(3) == "3 Läufe des Experten" and ev.laeufe_dativ(3) == "3 Läufen des Experten"


def test_kurve_aggregiert_mittel_ausfaelle_und_erklaerte_laeufe():
    def punkt(n, kl, ru, ok):
        return ev.Punkt(n, B.Bewertung(4.0, 4.0 - kl, kl, 1.0, 0.0), B.Bewertung(4.0, 4.0 - ru, ru, 1.0, 0.0), ok, 3)
    je_lab = [[punkt(1, 10.0, 1.0, True), punkt(3, 4.0, 6.0, False)], [punkt(1, 2.0, 3.0, True), punkt(3, 0.0, 0.0, True)]]
    z = ev.kurve(je_lab, ns=(1, 3))
    assert z[0]["klonen"] == 6.0 and z[0]["rueck"] == 2.0 and z[0]["klonen_ausfall"] == 1 and z[0]["rueck_ausfall"] == 0 and z[0]["erklaert"] == 2 and z[0]["einstufung"] == "besser"
    assert z[1]["klonen"] == 2.0 and z[1]["rueck"] == 3.0 and z[1]["rueck_ausfall"] == 1 and z[1]["erklaert"] == 1 and z[1]["einstufung"] == "gleichauf" and z[1]["runden"] == 3.0
    assert pytest.approx(z[0]["labyrinthe"]) == 2

"""Kennzahlen, Messreihen und Verdikt-Logik der Demo „Rückschluss auf das Ziel“. Jedes Verdikt ist eine reine Funktion (Art, Text)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import rsz_algorithm as A
import rsz_constants as C
import rsz_welt as W
from lerner import lerne
from rsz_rng import SplitMix64


@dataclass(frozen=True)
class Settings:
    groesse: int = C.DEFAULT_GROESSE
    regal: int = C.DEFAULT_REGAL            # Prozent
    seed: int = C.DEFAULT_SEED
    rutschen: int = C.DEFAULT_RUTSCHEN      # Prozent
    n: int = C.DEFAULT_N
    regel: int = C.DEFAULT_REGEL
    lam: int = C.DEFAULT_LAM                # Index in C.LAMBDAS

    @property
    def regel_name(self) -> str:
        return C.REGEL_NAMEN[self.regel]

    @property
    def lam_wert(self) -> float:
        return C.LAMBDAS[self.lam]


# --- Ein Labyrinth: welche Belohnung erklärt das Verhalten? -------------------------------------------------------------------------------------

ZEILEN_NAMEN = {
    "null": "R = 0 (überall null)",
    "konstant": f"konstant (überall {str(C.KONSTANTE).replace('.', ',')})",
    "nur_ziel": "nur Ziel (1 im Ziel, sonst 0)",
    "wahr": "wahre Belohnung (−1 außerhalb des Ziels, 0 im Ziel)",
    "rueck": "zurückgerechnet aus den Läufen",
    "zufall": "zufällig erklärend (eine Ecke von Kegel ∩ Würfel)",
}


@dataclass(frozen=True)
class BelohnungsZeile:
    schluessel: str
    name: str
    R: np.ndarray
    politik: np.ndarray            # Aktionsindex je Zustand (gierig zu Q*, Gleichstand zum kleinsten Index)
    bew: B.Bewertung
    erklaert_q: bool               # alle Paare sind für R optimal (Theorem 2, Prüfung mit Q*)
    erklaert_thm3: bool            # Theorem 3 (Matrixform) für die Politik „Paare, sonst gierig“
    gleich_experte: bool           # Politik gleich der des Experten in allen Zuständen außer dem Ziel
    runden: int = 0


def erklaert_thm3(lab, Rs: np.ndarray, paare) -> bool:
    """Theorem 3 für die Politik „gierig zu Q*(R), in den Zuständen der Paare die Aktion des Experten“: erfüllt genau dann, wenn alle Paare für R optimal sind."""
    pi = A.gierig(A.optimal_q(lab.P, Rs))
    for s, a in paare:
        pi[s] = a
    return A.thm3_erfuellt(lab.P, pi, Rs)


def _zeile(inst, schluessel: str, Rs: np.ndarray, paare, runden: int = 0) -> BelohnungsZeile:
    lab = inst.lab
    politik = A.politik_aus_belohnung(lab, Rs)
    maske = np.arange(lab.n_zustaende) != lab.ziel
    return BelohnungsZeile(schluessel, ZEILEN_NAMEN[schluessel], Rs, politik, A.bewerte_politik(inst, politik), A.erklaert(lab, Rs, paare), erklaert_thm3(lab, Rs, paare),
                           bool((politik[maske] == inst.aktion[maske]).all()), runden)


@dataclass(frozen=True)
class Analyse:
    inst: W.Instanz
    laeufe: list
    paare: list
    gesehen: np.ndarray            # bool je Zustand: steht im Datensatz
    klonen: B.Bewertung            # Verhaltensklonen (Tabelle) aus denselben Läufen
    zeilen: dict                   # Schlüssel -> BelohnungsZeile
    zufall_ok: bool                # die zufällig erklärende Belohnung erklärt die Läufe (sonst Zeile ohne diesen Haken)
    lp_ok: bool = True             # das lineare Programm der Regel war lösbar (sonst steht in der Zeile „zurückgerechnet“ R = 0)


def _oder_null(R, S: int) -> tuple:
    """(R, gelöst?): löst das LP nicht (HiGHS meldet einen Fehler), wird R = 0 gezeigt und der Fall als nicht gelöst gemeldet."""
    return (np.zeros(S), False) if R is None else (R, True)


def analysiere(settings: Settings) -> Analyse:
    inst = W.baue_labyrinth(settings.groesse, settings.regal, settings.seed, settings.rutschen)
    lab = inst.lab
    S = lab.n_zustaende
    laeufe = W.experten_laeufe(inst, settings.seed, settings.n)
    paare = W.paare_aus(laeufe)
    gesehen = np.zeros(S, dtype=bool)
    for s, _a in paare:
        gesehen[s] = True
    klonen = B.bewerte(lab, lerne(lab, paare, "Tabelle", 0), inst.aktion, inst.experte, inst.T)
    R_rueck, runden, _ok = A.rueckschluss(lab, paare, settings.regel, settings.lam_wert)
    R_rueck, lp_ok = _oder_null(R_rueck, S)
    rng = SplitMix64(settings.seed + C.ZUFALL_VERSATZ)
    ziel = np.array([rng.normal() for _ in range(S)])
    R_zufall, _r, ok_zufall = A.zufaellig_erklaerend(lab, paare, ziel)
    R_zufall, zufall_geloest = _oder_null(R_zufall, S)
    zeilen = {
        "null": _zeile(inst, "null", np.zeros(S), paare),
        "konstant": _zeile(inst, "konstant", np.full(S, C.KONSTANTE), paare),
        "nur_ziel": _zeile(inst, "nur_ziel", A.nur_ziel(lab), paare),
        "wahr": _zeile(inst, "wahr", A.wahre_belohnung(lab), paare),
        "rueck": _zeile(inst, "rueck", R_rueck, paare, runden),
        "zufall": _zeile(inst, "zufall", R_zufall, paare),
    }
    return Analyse(inst, laeufe, paare, gesehen, klonen, zeilen, bool(ok_zufall and zufall_geloest), lp_ok)


# --- Messreihen über feste Labyrinthe ---------------------------------------------------------------------------------------------------------

def feste_instanzen(groesse: int, regal: int, rutschen: int, seeds=C.SWEEP_SEEDS) -> list:
    return [(seed, W.baue_labyrinth(groesse, regal, seed, rutschen)) for seed in seeds]


@dataclass(frozen=True)
class Punkt:
    """Ein Labyrinth bei N Läufen: Verhaltensklonen (Tabelle) und Rückschluss mit derselben Regel."""
    n: int
    klonen: B.Bewertung
    rueck: B.Bewertung
    erklaert: bool
    runden: int


def kurve_instanz(inst, seed: int, regel: int, lam: float, ns=C.NS) -> list:
    laeufe = W.experten_laeufe(inst, seed, max(ns))
    punkte = []
    for n in ns:
        paare = W.paare_aus(laeufe[:n])
        klonen = B.bewerte(inst.lab, lerne(inst.lab, paare, "Tabelle", 0), inst.aktion, inst.experte, inst.T)
        R, runden, ok = A.rueckschluss(inst.lab, paare, regel, lam)
        R, geloest = _oder_null(R, inst.lab.n_zustaende)
        punkte.append(Punkt(n, klonen, A.bewerte_belohnung(inst, R), bool(ok and geloest), runden))
    return punkte


def einstufung(rueck: float, klonen: float) -> str:
    """Vorher festgelegte Regel (D3): „besser“ unter der Hälfte des Regrets des Verhaltensklonens, „schlechter“ über dem Doppelten, sonst „gleichauf“; Werte unter 1e-9 gelten als 0."""
    r = 0.0 if rueck < 1e-9 else rueck
    k = 0.0 if klonen < 1e-9 else klonen
    if r < C.BESSER_FAKTOR * k:
        return "besser"
    if r > C.SCHLECHTER_FAKTOR * k:
        return "schlechter"
    return "gleichauf"


def kurve(punkte_je_labyrinth: list, ns=C.NS) -> list:
    """Zeilen je N über alle Labyrinthe: mittlerer Regret und Ausfälle von Verhaltensklonen und Rückschluss, Zahl der Labyrinthe, in denen die Läufe erklärt sind, Einstufung."""
    zeilen = []
    for i, n in enumerate(ns):
        p = [labyrinth[i] for labyrinth in punkte_je_labyrinth]
        k = [x.klonen.regret for x in p]
        r = [x.rueck.regret for x in p]
        zeilen.append({"n": n, "labyrinthe": len(p), "klonen": float(np.mean(k)), "klonen_ausfall": sum(x.klonen.ausfall for x in p),
                       "rueck": float(np.mean(r)), "rueck_ausfall": sum(x.rueck.ausfall for x in p), "erklaert": sum(x.erklaert for x in p),
                       "runden": float(np.mean([x.runden for x in p])), "einstufung": einstufung(float(np.mean(r)), float(np.mean(k)))})
    return zeilen


def kurve_labyrinthe(paare_inst: list, regel: int, lam: float, ns=C.NS) -> list:
    return kurve([kurve_instanz(inst, seed, regel, lam, ns) for seed, inst in paare_inst], ns)


def ganze_politik(paare_inst: list, art: str, lam: float) -> dict:
    """Die ganze Politik des Experten als Eingabe (alle Zustände außer dem Ziel): Rückrechnung, Politik daraus, Vergleich mit dem Experten."""
    regrets, gleich, erkl = [], 0, 0
    for _seed, inst in paare_inst:
        lab = inst.lab
        paare = [(s, int(inst.aktion[s])) for s in range(lab.n_zustaende) if s != lab.ziel]
        R, _r, ok = A.rueckschluss_ganze_politik(lab, paare, art, lam)
        politik = A.politik_aus_belohnung(lab, R)
        maske = np.arange(lab.n_zustaende) != lab.ziel
        gleich += int((politik[maske] == inst.aktion[maske]).all())
        erkl += ok
        regrets.append(A.bewerte_politik(inst, politik).regret)
    return {"labyrinthe": len(regrets), "regret": float(np.mean(regrets)), "maximum": float(np.max(regrets)), "ausfall": sum(x > B.AUSFALL_SCHWELLE for x in regrets),
            "gleich": gleich, "erklaert": erkl}


def null_belohnung(paare_inst: list) -> dict:
    """R = 0 in jedem Zustand: Politik zum kleinsten Aktionsindex (Norden) in jedem Zustand."""
    regrets = [A.bewerte_belohnung(inst, np.zeros(inst.lab.n_zustaende)).regret for _seed, inst in paare_inst]
    return {"labyrinthe": len(regrets), "regret": float(np.mean(regrets)), "ausfall": sum(x > B.AUSFALL_SCHWELLE for x in regrets)}


def zufaellige_wahl(paare_inst: list, n: int, je_labyrinth: int = C.ZUFALL_JE_LABYRINTH) -> dict:
    """Je Labyrinth `je_labyrinth` zufällig erklärende Belohnungen (zufällige lineare Zielfunktion, Vervollständigung wie Regel E, λ = 0), jede mit dem Regret ihrer Politik.
    Nur Belohnungen, die die Läufe wirklich erklären, zählen („erklaert“ = Zahl dieser; „versuche“ = alle Versuche). Eine Stichprobe von LP-Ecken (Kegel ∩ Würfel für die gewählte Vervollständigung), keine Gleichverteilung über alle erklärenden Belohnungen."""
    regrets, versuche = [], 0
    for seed, inst in paare_inst:
        paare = W.paare_aus(W.experten_laeufe(inst, seed, n))
        rng = SplitMix64(seed + C.ZUFALL_VERSATZ + n)
        for _ in range(je_labyrinth):
            ziel = np.array([rng.normal() for _ in range(inst.lab.n_zustaende)])
            R, _r, ok = A.zufaellig_erklaerend(inst.lab, paare, ziel)
            versuche += 1
            if R is not None and ok:
                regrets.append(A.bewerte_belohnung(inst, R).regret)
    return {"n": n, "versuche": versuche, "erklaert": len(regrets), "regret": float(np.mean(regrets)), "median": float(np.median(regrets)), "maximum": float(np.max(regrets)),
            "ausfall": sum(x > B.AUSFALL_SCHWELLE for x in regrets)}


# Die Fälle der Tabelle „Wann lohnt der Rückschluss?“: (Name, Rutschen in %, Regel-Index); fest 10 × 10 mit 22 % Regalen, λ = 0,001
FAELLE_TEIL = (
    ("Teilwissen, A · Mindestrand, Rutschen 10 %", 10, 0),
    ("Teilwissen, A · Randsumme (Quelle), Rutschen 10 %", 10, 1),
    ("Teilwissen, E · Mindestrand, Rutschen 10 %", 10, 2),
    ("Teilwissen, A · Mindestrand, ohne Rutschen", 0, 0),
    ("Teilwissen, A · Randsumme (Quelle), ohne Rutschen", 0, 1),
)
FAELLE_GANZ = (
    ("Ganze Politik, Randsumme (Quelle), Rutschen 10 %", 10, "rand"),
    ("Ganze Politik, Mindestrand, Rutschen 10 %", 10, "mind"),
    ("Ganze Politik, Randsumme (Quelle), ohne Rutschen", 0, "rand"),
    ("Ganze Politik, Mindestrand, ohne Rutschen", 0, "mind"),
)
LAMBDA_FAELLE = 1e-3


def faelle(groesse: int = C.DEFAULT_GROESSE, regal: int = C.DEFAULT_REGAL, seeds=C.SWEEP_SEEDS) -> dict:
    """Alle Fälle der Tabelle über feste Labyrinthe. Ohne Rutschen liefert jeder Lauf denselben Weg: dort nur N = 1."""
    teil, ganz = [], []
    for name, rutschen, regel in FAELLE_TEIL:
        ns = C.NS if rutschen > 0 else (1,)
        teil.append({"name": name, "rutschen": rutschen, "regel": regel, "zeilen": kurve_labyrinthe(feste_instanzen(groesse, regal, rutschen, seeds), regel, LAMBDA_FAELLE, ns)})
    for name, rutschen, art in FAELLE_GANZ:
        ganz.append({"name": name, "rutschen": rutschen, "art": art, **ganze_politik(feste_instanzen(groesse, regal, rutschen, seeds), art, LAMBDA_FAELLE)})
    nullen = {rutschen: null_belohnung(feste_instanzen(groesse, regal, rutschen, seeds)) for rutschen in (0, 10)}
    return {"teil": teil, "ganz": ganz, "null": nullen}


# --- Anzeige ----------------------------------------------------------------------------------------------------------------------------------

def zahl(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def reihe_text(zeilen: list, schluessel: str, ns=C.NS) -> str:
    """Wert in den gezeigten N, z. B. „3,76 → 0,72 → 0,97 → 0,58 → 0,22“."""
    index = {z["n"]: z for z in zeilen}
    return " → ".join(zahl(index[n][schluessel]) for n in ns if n in index)


def laeufe_text(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufe'} des Experten"


def laeufe_dativ(n: int) -> str:
    return f"{n} {'Lauf' if n == 1 else 'Läufen'} des Experten"


def lam_text(lam: float) -> str:
    return str(lam).replace(".", ",")


# --- Verdikte (reine Funktionen: (Art, Text)) -----------------------------------------------------------------------------------------------

def verdict_einzeln(regel_name: str, analyse: Analyse, n: int) -> tuple:
    """Verdikt für ein Labyrinth: die zurückgerechnete Belohnung gegen Verhaltensklonen aus denselben Läufen."""
    z = analyse.zeilen["rueck"]
    klon = analyse.klonen.regret
    kopf = (f"{regel_name}, {laeufe_text(n)}: Regret {zahl(z.bew.regret)} (Verhaltensklonen aus denselben Läufen: {zahl(klon)}). ")
    if not analyse.lp_ok:
        return "warning", kopf + "Das lineare Programm der Regel war nicht lösbar (Meldung des Lösers); in der Zeile „zurückgerechnet“ steht stattdessen R = 0."
    if not z.erklaert_q:
        return "warning", kopf + ("Die zurückgerechnete Belohnung erklärt die Läufe nicht: In mindestens einem Feld der Läufe ist die Aktion des Experten für sie nicht optimal "
                                  "(die Regel hat keine erklärende Belohnung gefunden; bei Regel A hörte die Alternation nach höchstens 40 Runden auf).")
    if z.bew.regret < 1e-9:
        return "success", kopf + "Die Politik zur zurückgerechneten Belohnung erzielt dieselbe Rückgabe wie der Experte; die Belohnung erklärt die Läufe."
    stufe = einstufung(z.bew.regret, klon)
    if stufe == "besser":
        return "success", kopf + "Die Belohnung erklärt die Läufe, und der Regret liegt unter der Hälfte des Verhaltensklonens (feste Regel dieser Demo, nur für dieses Labyrinth)."
    if stufe == "schlechter":
        return "warning", kopf + "Die Belohnung erklärt die Läufe, aber der Regret liegt über dem Doppelten des Verhaltensklonens: Erklären heißt nicht, die richtige Politik zu treffen."
    return "info", kopf + "Die Belohnung erklärt die Läufe; der Regret liegt zwischen der Hälfte und dem Doppelten des Verhaltensklonens (gleichauf nach der festen Regel dieser Demo)."


def verdict_kurve(regel_name: str, rutschen: int, zeilen: list) -> tuple:
    """Verdikt über die Kurve (Zeilen aus `kurve`): in wie vielen der gezeigten N liegt der Rückschluss vor dem Verhaltensklonen (vorher festgelegte Regel D3, auf die Mittel)."""
    m = len(zeilen)
    n_lab = zeilen[0]["labyrinthe"]
    stufen = [z["einstufung"] for z in zeilen]
    besser, schlechter = stufen.count("besser"), stufen.count("schlechter")
    z0, z1 = zeilen[0], zeilen[-1]
    liste = ", ".join(f"N = {z['n']}: {z['einstufung']}" for z in zeilen)
    kopf = (f"{regel_name}, {n_lab} Labyrinthe, Rutschen {rutschen} %: Regret im Mittel bei {laeufe_dativ(z0['n'])} {zahl(z0['rueck'])} (Verhaltensklonen {zahl(z0['klonen'])}), "
            f"bei {laeufe_dativ(z1['n'])} {zahl(z1['rueck'])} ({zahl(z1['klonen'])}); Ausfälle {z0['rueck_ausfall']} → {z1['rueck_ausfall']} gegen {z0['klonen_ausfall']} → {z1['klonen_ausfall']} von {n_lab}. "
            f"Einstufung nach der festen Regel (besser unter der Hälfte, schlechter über dem Doppelten des Regrets des Verhaltensklonens): {liste}. ")
    if all(z["rueck"] < 1e-9 and z["klonen"] < 1e-9 for z in zeilen):
        return "info", kopf + "Beide haben in jedem N den Regret 0: Hier gibt es nichts zu vergleichen."
    if besser == m:
        return "success", kopf + "Der Rückschluss liegt in jedem gezeigten N vorn."
    if schlechter == m:
        return "warning", kopf + "Der Rückschluss liegt in jedem gezeigten N hinter dem Verhaltensklonen."
    if besser == 0 and schlechter == 0:
        return "info", kopf + "Kein gezeigtes N zeigt einen Unterschied nach dieser Regel."
    return "info", kopf + f"Die Einstufung wechselt mit N: besser in {besser}, schlechter in {schlechter} von {m} gezeigten N."

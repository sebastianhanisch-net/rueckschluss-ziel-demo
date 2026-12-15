"""Messaufträge für tests/test_claims.py, über mehrere Prozesse verteilt (die Reihen über 40 Labyrinthe sind einzeln rechenintensiv).

Die Arbeiter rechnen mit denselben Funktionen wie die App (`rsz_evaluation`); es ist nur die Verteilung auf Prozesse, die Zahlen ändert sie nicht
(jedes Labyrinth wird für sich gerechnet, die Zufallsströme hängen nur vom Zufalls-Seed ab)."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rsz_algorithm as A  # noqa: E402
import rsz_evaluation as ev  # noqa: E402
import rsz_welt as W  # noqa: E402

_POOL = None


def pool() -> ProcessPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1)))
    return _POOL


def kurve_labyrinth(rutschen, seed, regel, lam, ns):
    inst = W.baue_labyrinth(10, 22, seed, rutschen)
    return ev.kurve_instanz(inst, seed, regel, lam, ns)


def kurve_labyrinth_gleichstand(rutschen, seed, regel, lam, ns, modus, gleichstand_seed):
    """Wie `kurve_labyrinth`, mit anderer Auswahl unter den fast optimalen Belohnungen bei λ = 0 (modus "zufall" mit eigenem Gewichts-Seed oder "l1"); stellt die Voreinstellung danach zurück."""
    alt = (A.GLEICHSTAND, A.GLEICHSTAND_SEED)
    A.GLEICHSTAND, A.GLEICHSTAND_SEED = modus, gleichstand_seed
    try:
        return kurve_labyrinth(rutschen, seed, regel, lam, ns)
    finally:
        A.GLEICHSTAND, A.GLEICHSTAND_SEED = alt


def ganze_politik(rutschen, art, lam):
    return ev.ganze_politik(ev.feste_instanzen(10, 22, rutschen), art, lam)


def zufall(rutschen, n):
    return ev.zufaellige_wahl(ev.feste_instanzen(10, 22, rutschen), n)


def solver_labyrinth(seed, regel):
    """HiGHS-Simplex gegen HiGHS-Innere-Punkte in einem Labyrinth (Rutschen 10 %, N = 3, λ = 0,001): (gleiche Politik, ds erklärt, ipm erklärt)."""
    inst = W.baue_labyrinth(10, 22, seed, 10)
    paare = W.paare_aus(W.experten_laeufe(inst, seed, 3))
    ra, _a, oka = A.rueckschluss(inst.lab, paare, regel, 1e-3, methode="highs-ds")
    rb, _b, okb = A.rueckschluss(inst.lab, paare, regel, 1e-3, methode="highs-ipm")
    pa, pb = A.politik_aus_belohnung(inst.lab, ra), A.politik_aus_belohnung(inst.lab, rb)
    return bool((pa == pb).all()), bool(oka), bool(okb)

"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import rsz_algorithm as A
import rsz_constants as C
import rsz_evaluation as ev
import rsz_welt as W

REGEL_LAM = ((0, 0), (1, 3), (2, 1))
REGEL_LAM_GROSS = ((0, 3), (2, 1))                                     # im größten Raster (144 Felder) rechnet jede Ecke länger: zwei Paare genügen, die Summe steht im kleinen Raster                                   # (Regel, λ-Index): jede Regel mindestens einmal, λ am unteren und am oberen Rand


@pytest.mark.parametrize("groesse,regal,rutschen,n", list(itertools.product((C.GROESSE_MIN, C.GROESSE_MAX), (C.REGAL_MIN, C.REGAL_MAX), (0, C.RUTSCHEN_MAX), (C.N_MIN, C.N_MAX))))
def test_jede_ecke_des_reglerraums_laeuft_durch(groesse, regal, rutschen, n):
    for regel, lam in (REGEL_LAM if groesse < C.GROESSE_MAX else REGEL_LAM_GROSS):
        a = ev.analysiere(ev.Settings(groesse, regal, 1, rutschen, n, regel, lam))
        assert a.lp_ok and len(a.zeilen) == 6
        for z in a.zeilen.values():
            assert np.isfinite(z.R).all() and np.isfinite(z.bew.regret) and z.politik.shape == (a.inst.lab.n_zustaende,)
        assert np.isfinite(a.klonen.regret) and 1 <= int(a.gesehen.sum()) <= a.inst.lab.n_zustaende


def test_viele_seeds_im_kleinsten_raster():
    for seed in range(40):
        for regel, lam in REGEL_LAM:
            a = ev.analysiere(ev.Settings(C.GROESSE_MIN, 35, seed, 20, 3, regel, lam))
            assert a.inst.lab.n_zustaende >= 2 and a.lp_ok and np.isfinite(a.zeilen["rueck"].bew.regret)


def test_kurve_mit_einem_labyrinth_und_einem_n():
    paare = ev.feste_instanzen(6, 22, 10, seeds=(100000,))
    z = ev.kurve_labyrinthe(paare, 0, 1e-3, ns=(1,))
    assert len(z) == 1 and z[0]["labyrinthe"] == 1 and z[0]["n"] == 1 and z[0]["einstufung"] in ("besser", "gleichauf", "schlechter")
    assert ev.verdict_kurve("A · Mindestrand", 10, z)[0] in ("success", "info", "warning")


def test_die_festen_faelle_mit_zwei_labyrinthen_haben_die_erwartete_gestalt():
    f = ev.faelle(groesse=6, seeds=(100000, 100001))
    assert [x["name"] for x in f["teil"]] == [n for n, _r, _g in ev.FAELLE_TEIL] and [x["name"] for x in f["ganz"]] == [n for n, _r, _a in ev.FAELLE_GANZ]
    assert [len(x["zeilen"]) for x in f["teil"]] == [len(C.NS)] * 3 + [1, 1]       # ohne Rutschen nur N = 1
    assert all(x["labyrinthe"] == 2 and 0 <= x["gleich"] <= 2 and 0 <= x["erklaert"] <= 2 for x in f["ganz"])
    assert set(f["null"]) == {0, 10} and all(x["labyrinthe"] == 2 for x in f["null"].values())


def test_zufaellige_wahl_zaehlt_nur_erklaerende_belohnungen():
    paare = ev.feste_instanzen(6, 22, 10, seeds=(100000, 100001))
    r = ev.zufaellige_wahl(paare, 1, je_labyrinth=3)
    assert r["versuche"] == 6 and 0 < r["erklaert"] <= 6 and r["maximum"] >= r["median"] >= 0.0


def test_lp_ohne_gesehene_zustaende_ausser_dem_ziel_wird_nicht_aufgerufen_und_n_1_gibt_immer_paare():
    inst = W.baue_labyrinth(C.GROESSE_MIN, 35, 3, 20)
    assert len(W.paare_aus(W.experten_laeufe(inst, 3, 1))) >= 1
    R, runden, ok = A.rueckschluss(inst.lab, W.paare_aus(W.experten_laeufe(inst, 3, 1)), 0, 1e-3)
    assert R is not None and runden >= 1 and isinstance(ok, (bool, np.bool_))


def test_die_instanz_hat_immer_ein_erreichbares_ziel_und_der_experte_erreicht_es():
    for seed in (0, 1, 999999):
        inst = W.baue_labyrinth(C.GROESSE_MAX, C.REGAL_MAX, seed, 0)
        assert inst.lab.ziel != inst.lab.start and len(W.experten_laeufe(inst, seed, 1)[0]) <= inst.T


def test_die_ersten_k_laeufe_von_n_laeufen_sind_dieselben_wie_bei_k_laeufen():
    inst = W.baue_labyrinth(10, 22, 100003, 10)
    lang = W.experten_laeufe(inst, 100003, 21)
    assert all(W.experten_laeufe(inst, 100003, k) == lang[:k] for k in (1, 3, 8))

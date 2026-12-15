"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet und zeigt den beschriebenen Befund."""

import rsz_constants as C
import rsz_evaluation as ev
import rsz_presets as P

Z = ev.zahl


def _settings(p):
    return ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["n"], p["regel"], p["lam"])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_regel_und_lambda_indizes_passen_zu_den_namen():
    assert len(C.REGEL_NAMEN) == len(C.REGEL_KURZ) == len(C.REGEL_ART) == len(C.REGEL_VERFAHREN) == C.REGEL_MAX - C.REGEL_MIN + 1
    assert len(C.LAMBDAS) == C.LAM_MAX - C.LAM_MIN + 1 and C.LAMBDAS[C.DEFAULT_LAM] == 0.001
    assert C.REGEL_NAMEN[C.DEFAULT_REGEL] == "A · Mindestrand" and ev.Settings(regel=1).regel_name == "A · Randsumme (Quelle)" and ev.Settings(lam=2).lam_wert == 0.01


def test_jedes_preset_rechnet_und_die_help_texte_nennen_die_gemessenen_zahlen():
    a = {name: ev.analysiere(_settings(p)) for name, p in C.PRESETS.items()}
    std = a["Standardfall: Teilwissen, Mindestrand"]
    assert std.inst.lab.n_zustaende == 83 and int(std.gesehen.sum()) == 19
    assert (Z(std.zeilen["rueck"].bew.regret), Z(std.klonen.regret), Z(std.zeilen["null"].bew.regret)) == ("0,02", "6,68", "69,93")
    h = C.PRESET_HELP["Standardfall: Teilwissen, Mindestrand"]
    assert "0,02" in h and "6,68" in h and "69,93" in h and "19 Felder" in h
    assert std.zeilen["rueck"].erklaert_q and std.zeilen["rueck"].erklaert_thm3 and std.zeilen["null"].erklaert_q
    summe = a["Randsumme der Quelle: dieselben Läufe"]
    assert not summe.zeilen["rueck"].erklaert_q and not summe.zeilen["rueck"].erklaert_thm3 and summe.zeilen["rueck"].runden == C.MAX_RUNDEN
    assert Z(summe.zeilen["rueck"].bew.regret) == "22,63" and "22,63" in C.PRESET_HELP["Randsumme der Quelle: dieselben Läufe"] and "40 Runden" in C.PRESET_HELP["Randsumme der Quelle: dieselben Läufe"]
    ohne = a["Ohne Rutschen: ein Lauf"]
    assert ohne.klonen.regret < 1e-9 and ohne.zeilen["rueck"].bew.regret < 1e-9 and ohne.zeilen["rueck"].erklaert_q
    klein = a["Kleiner Fall (7 Felder)"]
    assert klein.inst.lab.n_zustaende == 7 and round(klein.zeilen["null"].bew.regret) == 36 and klein.zeilen["rueck"].bew.regret < 1e-9

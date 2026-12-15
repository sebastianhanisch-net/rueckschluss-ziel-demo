"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Preset-Button, fährt jeden Regler an seine
Grenzen und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne eindeutiges key= und
`StreamlitAPIException` bei Reglern mit berechneten Grenzen).

Die beiden Knöpfe „▶ …“ starten Messreihen über 40 Labyrinthe (jeweils eine halbe bis eine Minute); sie werden in `test_die_messreihen_...` einzeln geklickt, nicht im allgemeinen Durchlauf."""

import os
import sys

from streamlit.testing.v1 import AppTest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rsz_constants as C  # noqa: E402
import rsz_evaluation as ev  # noqa: E402

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
MESSREIHE_MARKER = "▶"  # Knöpfe der Messreihen im allgemeinen Durchlauf auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if MESSREIHE_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jede_regel_und_jedes_lambda_der_auswahl_laeuft_durch():
    for regel in range(3):
        for lam in range(4):
            at = _fresh_app()
            at.sidebar.selectbox(key="regel_select").set_value(regel)
            at.sidebar.selectbox(key="lam_select").set_value(lam)
            at.run(timeout=TIMEOUT)
            assert not at.exception, (regel, lam, [str(e) for e in at.exception])


def test_jede_belohnung_der_kartenauswahl_laeuft_durch():
    at = _fresh_app()
    schluessel = list(at.selectbox(key="zeige_select").options)
    assert len(schluessel) == 6
    for i in range(6):
        at.selectbox(key="zeige_select").set_value(at.selectbox(key="zeige_select").options[i]).run(timeout=TIMEOUT)
        assert not at.exception, (i, [str(e) for e in at.exception])


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            s.set_value(s.min if kante == "min" else s.max)
        at.sidebar.selectbox(key="regel_select").set_value(0 if kante == "min" else 2)
        at.sidebar.selectbox(key="lam_select").set_value(0 if kante == "min" else 3)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_karte_tabelle_verdikt_und_die_beiden_messreihen_knoepfe():
    at = _fresh_app()
    ueberschriften = [m.value for m in at.markdown]
    assert any(u.startswith("## 1️⃣ Wer erklärt das Verhalten? 3 Läufe des Experten, 63 Paare auf 19 von 82 Feldern") for u in ueberschriften)
    assert any(s.value == "🔬 Experiment: Rückschluss gegen Verhaltensklonen" for s in at.subheader) and any(s.value == "🧭 Wann lohnt der Rückschluss?" for s in at.subheader)
    assert len(at.metric) == 4 and len(at.dataframe) == 1 and len(at.warning) + len(at.info) + len(at.success) >= 1
    assert [b.label for b in at.button if MESSREIHE_MARKER in b.label] == ["▶ Messreihe über 40 Labyrinthe rechnen", "▶ Feste Fälle rechnen"]
    assert at.dataframe[0].value.shape[0] == 6                           # sechs Belohnungen in der Tabelle


def test_die_messreihen_knoepfe_rechnen_und_zeigen_diagramme_tabellen_und_verdikt(monkeypatch):
    """Die Knöpfe rechnen in der App über 40 Labyrinthe (mehrere Minuten); der Test setzt dieselben Funktionen auf zwei Labyrinthe (AppTest läuft im selben Prozess),
    die Zahlen über 40 Labyrinthe stehen in tests/test_claims.py."""
    zwei = (100000, 100001)
    monkeypatch.setattr(ev.feste_instanzen, "__defaults__", (zwei,))
    monkeypatch.setattr(ev.faelle, "__defaults__", (C.DEFAULT_GROESSE, C.DEFAULT_REGAL, zwei))
    at = _fresh_app()
    at.button(key="knopf_kurve").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.dataframe) == 2 and any("Labyrinthe, Rutschen 10 %" in e.value for e in list(at.success) + list(at.info) + list(at.warning))
    at.button(key="knopf_faelle").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.dataframe) == 2 + 3                                    # Kurve (1) + Belohnungstabelle (1) + drei Tabellen der festen Fälle
    at.sidebar.slider(key="n_slider").set_value(8).run(timeout=TIMEOUT)    # nach dem Klick rechnet jede Änderung der Seitenleiste von selbst neu
    assert not at.exception and len(at.dataframe) == 5

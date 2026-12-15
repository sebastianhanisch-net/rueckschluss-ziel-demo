"""Rückschluss auf das Ziel: Welche Belohnung steckt hinter dem Verhalten? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Siebtes Stück der Reihe „Imitation Learning“. Statt die Aktionen des Experten zu kopieren, rechnet die Demo aus seinen Läufen eine Belohnung zurück, für die er optimal wäre
(Zustandsbelohnung, bekanntes Übergangsmodell, Ng und Russell 2000), und plant dann mit ihr. Gezeigt wird, dass sehr viele Belohnungen dasselbe Verhalten erklären und dass
die Wahl über die Politik entscheidet.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import bewertung as B
import rsz_constants as C
import rsz_evaluation as ev
from rsz_layout import dunkles_design, kopf_css
from rsz_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from rsz_visualization import build_ausfaelle, build_karte, build_kurve

st.set_page_config(page_title="Rückschluss auf das Ziel – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=16)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_data(show_spinner=False, max_entries=8)
def _kurve40(groesse, regal, rutschen, regel, lam):
    return ev.kurve_labyrinthe(ev.feste_instanzen(groesse, regal, rutschen), regel, C.LAMBDAS[lam])


@st.cache_data(show_spinner=False)
def _faelle():
    return ev.faelle()


def _knopf(name: str, beschriftung: str, hilfe: str) -> bool:
    """Rechnet erst nach einem Klick (die Messreihen dauern etwa eine halbe bis eine Minute); danach rechnet jede Änderung der Seitenleiste von selbst neu."""
    if st.button(beschriftung, key=f"knopf_{name}", help=hilfe):
        st.session_state[f"an_{name}"] = True
    return bool(st.session_state.get(f"an_{name}", False))


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in rsz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Rückschluss auf das Ziel: Welche Belohnung steckt hinter dem Verhalten?")
st.markdown(
    """
Beim **Rückschluss auf das Ziel** (inverses Verstärkungslernen) kopiert ein Lerner nicht, was der Experte tut. Er rechnet aus dessen Läufen eine **Belohnung** zurück, für die das Verhalten optimal wäre,
und plant dann selbst mit ihr. Die Kernfrage: **Welche Belohnung nimmt man, wenn sehr viele dasselbe Verhalten erklären?** Die Belohnung „überall null“ erklärt jedes Verhalten, jede Konstante ebenso,
und mit ihr läuft der Roboter ziellos. Mit der ganzen Politik des Experten als Eingabe ist der Rückschluss ein Umweg; mit Läufen, die nur einen Teil der Felder abdecken, hängt das Ergebnis an der Auswahlregel.
Dies ist das siebte Stück einer Reihe zum **Lernen aus Demonstrationen** (Imitation Learning); es baut auf „Verhaltensklonen“ und „Wie viele Demonstrationen reichen?“ auf.

Weiter unten: **1️⃣ Wer erklärt das Verhalten?** (sechs Belohnungen auf einer Karte), **2️⃣ Rückschluss gegen Verhaltensklonen** über 40 feste Labyrinthe, die Tabelle **🧭 Wann lohnt der Rückschluss?**,
ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Dasselbe Labyrinth wie in den Stücken davor:** Der Experte (Value Iteration, γ = 0,99) läuft **N-mal** von Start zu Ziel. Neu ist die **Belohnung als Zustandsbelohnung** R(s) und das **bekannte Übergangsmodell**:
   Die Läufe liefern Paare (Feld, Richtung), und gesucht wird eine Belohnung R, für die jede Richtung eines Paares optimal ist. Das sagt **Theorem 3** von Ng und Russell als lineare Ungleichungen in R (siehe unten).
2. **Die Regel wählt aus:** Auf Feldern, die in den Läufen nicht vorkommen, ist das Verhalten unbekannt. Die drei Regeln der Seitenleiste lösen je ein lineares Programm, das den **kleinsten Rand** (Mindestrand) oder die **Summe der Ränder**
   der Ungleichungen maximiert (Letzteres ist die Heuristik aus Abschnitt 3.2 der Quelle) und eine L1-Strafe λ · ‖R‖₁ abzieht. **Die Alternation, der Mindestrand und die erzwungene Vervollständigung sind eigene Varianten dieser Demo, nicht aus der Quelle.**
3. **Gemessen wird der Regret der Politik zur gefundenen Belohnung** (gierig zu Q*, exakt bewertet wie in den Stücken davor), gegen **Verhaltensklonen** aus denselben Läufen. Ein **Ausfall** ist ein Regret über 5 (eine Messkonvention dieser Linie).
   Der Vergleich ist **kein fairer Wettkampf**: Der Rückschluss nutzt das Übergangsmodell, das Verhaltensklonen nicht kennt.

*Abgrenzung:* Die Demo „Ziel lernen“ der Website rechnet ein Ziel für eine **einmalige** Zuordnung zurück; hier geht es um **Folgen von Entscheidungen** mit Übergangsmodell.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des Rasters", *bounds("groesse_slider"), key="groesse_slider", help="Das Labyrinth ist quadratisch; der Start liegt unten links, die Packstation oben rechts.")
    regal = st.slider("Regale in % der Felder", *bounds("regal_slider"), key="regal_slider", help="Wahrscheinlichkeit, mit der ein Feld ein Regal ist (der tatsächliche Anteil schwankt je Labyrinth). Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider", help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen (je die Hälfte). Ohne Rutschen läuft der Experte immer denselben Weg: Jeder Lauf zeigt dieselben Felder.")
    seed = st.number_input("Zufalls-Seed des Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🧭 Rückschluss")
    n = st.slider("Läufe des Experten N", *bounds("n_slider"), key="n_slider", help="Aus wie vielen Läufen des Experten die Belohnung zurückgerechnet wird. Die Kurven unten rechnen immer N = 1, 3, 8, 21 und 55.")
    regel = st.selectbox("Regel", options=list(range(C.REGEL_MIN, C.REGEL_MAX + 1)), format_func=lambda i: C.REGEL_NAMEN[i], key="regel_select",
                         help="A: Zeilen und Ränder nur in den Feldern der Läufe, die Politik auf den übrigen Feldern ist gierig zur letzten Belohnung (Alternation, bis die Läufe erklärt sind, höchstens 40 Runden). "
                              "E: zusätzlich Zeilen auf allen Feldern, die Belohnung erklärt die Läufe (in allen gemessenen Fällen, bis auf numerische Toleranz). Mindestrand: maximiert den kleinsten Rand; Randsumme: die Summe der Ränder (Heuristik aus Abschnitt 3.2 der Quelle). Alle drei sind eigene Varianten mit Alternation bzw. erzwungener Vervollständigung.")
    lam = st.selectbox("Strafe λ (L1)", options=list(range(C.LAM_MIN, C.LAM_MAX + 1)), format_func=lambda i: ev.lam_text(C.LAMBDAS[i]), key="lam_select",
                       help="Gewicht der L1-Strafe auf R (kleine Beträge von R werden bevorzugt). Bei 0 gibt es keine Vorliebe: Unter den fast optimalen Belohnungen gilt eine feste Zufallsauswahl (README). Die Werte wurden nur für γ = 0,99 eingestellt; für andere γ ist die Wahl nicht untersucht.")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen),
                   "n_slider": int(n), "regel_select": int(regel), "lam_select": int(lam)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(n), int(regel), int(lam))
a = _analyse(settings)
lab = a.inst.lab
S = lab.n_zustaende
z_rueck = a.zeilen["rueck"]

# --- 1. Ein Labyrinth: wer erklärt das Verhalten? ------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Wer erklärt das Verhalten? {ev.laeufe_text(settings.n)}, {len(a.paare)} Paare auf {int(a.gesehen.sum())} von {S - 1} Feldern")
schluessel = st.selectbox("Belohnung auf der Karte", options=list(ev.ZEILEN_NAMEN), format_func=lambda k: ev.ZEILEN_NAMEN[k], index=list(ev.ZEILEN_NAMEN).index("rueck"), key="zeige_select",
                          help="Die Karte zeigt die gewählte Belohnung R(s) (Farbe des Feldes) und die Politik, die man mit ihr rechnet (Pfeile). Die Tabelle darunter zeigt alle sechs.")
z = a.zeilen[schluessel]
st.plotly_chart(build_karte(lab, z.R, z.politik, a.inst.aktion, a.gesehen), width="stretch", key="karte")
st.caption(
    "Feldfarbe: die Belohnung R(s) (hellrot negativ, hell null, hellgrün positiv, fest von −1 bis 1). **Blauer Rahmen: das Feld steht in den Läufen des Experten.** Pfeile: die Politik, die man mit dieser Belohnung rechnet "
    "(**grün** wie der Experte, **rot** anders; bei Gleichstand gilt der kleinste Richtungsindex, Norden zuerst). Schwarzer Kreis: Start."
)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Regret dieser Belohnung", ev.zahl(z.bew.regret), delta=f"Ausfall: {'ja' if z.bew.ausfall else 'nein'}", delta_color="off")
m2.metric("Regret des Rückschlusses", ev.zahl(z_rueck.bew.regret), delta=f"{settings.regel_name}, λ = {ev.lam_text(settings.lam_wert)}", delta_color="off")
m3.metric("Verhaltensklonen aus denselben Läufen", ev.zahl(a.klonen.regret), delta="Tabelle", delta_color="off")
m4.metric("Runden der Regel", f"{z_rueck.runden}", delta=f"Läufe erklärt: {'ja' if z_rueck.erklaert_q else 'nein'}", delta_color="off")
kind, text = ev.verdict_einzeln(settings.regel_name, a, settings.n)
getattr(st, kind)(text)

tabelle = [{"Belohnung": zz.name, "erklärt die Läufe (Theorem 3)": "ja" if zz.erklaert_thm3 else "nein", "erklärt die Läufe (Q*, Theorem 2)": "ja" if zz.erklaert_q else "nein",
            "Politik wie der Experte": "ja" if zz.gleich_experte else "nein", "Regret": ev.zahl(zz.bew.regret), "Ausfall": "ja" if zz.bew.ausfall else "nein"} for zz in a.zeilen.values()]
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(
    "Die beiden Spalten „erklärt“ prüfen dasselbe auf zwei Wegen (Matrixform von Theorem 3 und Q* durch Politikiteration nach Theorem 2); sie stimmen in allen Tests überein. "
    f"**R = 0 und die Konstante** erklären jedes Verhalten (Bemerkung der Quelle) und geben zusammen mit dem Gleichstand „kleinster Index“ dieselbe Politik. **Die wahre Belohnung und „nur Ziel“** sind im Labyrinth einfach; "
    "die Wahl zwischen erklärenden Belohnungen zeigt sich erst, wenn man aus den Läufen eine auswählen muss. "
    + ("**Die zufällig erklärende Belohnung** maximiert eine zufällige lineare Zielfunktion über die Belohnungen, die die Läufe mit der gewählten Vervollständigung erklären (eine Ecke von Kegel ∩ [−1, 1]^S), **keine** Gleichverteilung über alle erklärenden Belohnungen; der Zufalls-Seed der Zielfunktion folgt dem des Labyrinths. "
       if a.zufall_ok else "**Die zufällig erklärende Belohnung** erklärt hier die Läufe nicht (numerisch); sie bleibt in der Tabelle, damit das sichtbar ist. ")
)

st.markdown("---")

# --- 2. Kurve über 40 Labyrinthe -------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Rückschluss gegen Verhaltensklonen")
st.caption(
    f"{len(C.SWEEP_SEEDS)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}) mit Kantenlänge, Regalanteil und Rutschen aus der Seitenleiste; in jedem wird aus den ersten N Läufen des Experten "
    f"mit der Regel „{settings.regel_name}“ und λ = {ev.lam_text(settings.lam_wert)} eine Belohnung zurückgerechnet und mit **Verhaltensklonen (Tabelle)** aus denselben Läufen verglichen. "
    f"Ein **Ausfall** ist ein Regret über {B.AUSFALL_SCHWELLE:.0f} (eine Messkonvention dieser Linie, keine Größe aus der Literatur). Die Rechnung dauert je nach Einstellung etwa eine halbe Minute und wird gemerkt."
)
if _knopf("kurve", "▶ Messreihe über 40 Labyrinthe rechnen", "Löst für jedes der 40 Labyrinthe und jedes N = 1, 3, 8, 21, 55 ein lineares Programm (Alternation); dauert etwa eine halbe Minute."):
    with st.spinner("Rechne 40 Labyrinthe …"):
        zeilen40 = _kurve40(settings.groesse, settings.regal, settings.rutschen, settings.regel, settings.lam)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Regret im Mittel über die Labyrinthe**")
        st.plotly_chart(build_kurve(zeilen40, C.REGEL_KURZ[settings.regel], markiere=settings.n if settings.n in C.NS else None), width="stretch", key="kurve40")
    with c2:
        st.markdown("**Ausfälle**")
        st.plotly_chart(build_ausfaelle(zeilen40, C.REGEL_KURZ[settings.regel]), width="stretch", key="ausfaelle40")
    kind, text = ev.verdict_kurve(settings.regel_name, settings.rutschen, zeilen40)
    getattr(st, kind)(text)
    tabelle = [{"Läufe des Experten N": x["n"], "Regret Verhaltensklonen": ev.zahl(x["klonen"]), "Regret Rückschluss": ev.zahl(x["rueck"]), "Ausfälle Verhaltensklonen": x["klonen_ausfall"],
                "Ausfälle Rückschluss": x["rueck_ausfall"], "Läufe erklärt (Labyrinthe)": f"{x['erklaert']} von {x['labyrinthe']}", "Einstufung": x["einstufung"]} for x in zeilen40]
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.caption(
        "Die Einstufung folgt einer vorher festgelegten Regel dieser Demo: „besser“, wenn der mittlere Regret des Rückschlusses unter der Hälfte des mittleren Regrets des Verhaltensklonens liegt, „schlechter“ über dem Doppelten, sonst „gleichauf“. "
        "Regret im Mittel und Ausfälle können verschieden urteilen. Die Alternation kann zyklieren; „Läufe erklärt“ zählt die Labyrinthe, in denen die gefundene Belohnung alle Paare erklärt, die Kurve rechnet alle 40."
    )

st.markdown("---")

# --- Wann lohnt der Rückschluss ----------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Wann lohnt der Rückschluss?")
st.caption(
    f"Feste Fälle, je {len(C.SWEEP_SEEDS)} feste Labyrinthe, **fest** 10 × 10 mit 22 % Regalen und λ = {ev.lam_text(ev.LAMBDA_FAELLE)}, unabhängig von der Seitenleiste: die ganze Politik als Eingabe (der Umweg), "
    "Teilwissen aus N Läufen mit den drei Regeln, und die Belohnung R = 0. Die Rechnung dauert etwa eine Minute und wird gemerkt."
)
if _knopf("faelle", "▶ Feste Fälle rechnen", "Rechnet die feste Tabelle (fünf Fälle mit Teilwissen, vier mit der ganzen Politik, R = 0); dauert etwa eine Minute."):
    with st.spinner("Rechne die festen Fälle …"):
        f = _faelle()
    st.markdown("**Die ganze Politik als Eingabe (alle Felder außer dem Ziel)**")
    tabelle = [{"Fall": x["name"], "Regret im Mittel": ev.zahl(x["regret"]), "Maximum": ev.zahl(x["maximum"]), "Ausfälle": f"{x['ausfall']} von {x['labyrinthe']}",
                "Politik wie der Experte": f"{x['gleich']} von {x['labyrinthe']}", "Läufe erklärt": f"{x['erklaert']} von {x['labyrinthe']}"} for x in f["ganz"]]
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.markdown("**Teilwissen: nur die Felder aus N Läufen des Experten**")
    tabelle = []
    for x in f["teil"]:
        zz = x["zeilen"]
        tabelle.append({"Fall": x["name"], "Regret Verhaltensklonen, N = 1, 3, 8, 21, 55": ev.reihe_text(zz, "klonen", tuple(q["n"] for q in zz)),
                        "Regret Rückschluss": ev.reihe_text(zz, "rueck", tuple(q["n"] for q in zz)),
                        "Ausfälle Rückschluss (N = 1 → letztes N)": f"{zz[0]['rueck_ausfall']} → {zz[-1]['rueck_ausfall']} von {zz[0]['labyrinthe']}",
                        "Einstufung je N": ", ".join(q["einstufung"] for q in zz)})
    st.dataframe(tabelle, hide_index=True, width="stretch")
    st.markdown("**Die Belohnung R = 0** (jedes Verhalten erklärt; Gleichstand: Norden)")
    st.dataframe([{"Rutschen": f"{r} %", "Regret im Mittel": ev.zahl(x["regret"]), "Ausfälle": f"{x['ausfall']} von {x['labyrinthe']}"} for r, x in sorted(f["null"].items())], hide_index=True, width="stretch")
    st.caption(
        "Gelesen werden die Zahlen so: Die ganze Politik zu kennen und trotzdem eine Belohnung zurückzurechnen ist ein Umweg; ob er die Politik des Experten trifft, hängt an der Zielfunktion und am Gleichstand (Spalte „Politik wie der Experte“). "
        "Beim Teilwissen entscheidet die Regel. Alle Fälle gelten nur für diese 40 Labyrinthe, λ = 0,001 und γ = 0,99; die Regeln wurden an Labyrinthen dieser Menge eingestellt, die Messreihen hier sind deshalb teilweise Einstellungsmenge; unabhängig ist nur die Gegenprobe in der README."
    )

st.markdown("---")

# --- Von Hand ----------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: sieben Felder, ein Lauf"):
    st.markdown(
        """
Der **Kleine Fall** (Schnellstart oben) ist das 4 × 4-Labyrinth mit Zufalls-Seed 422 ohne Rutschen: sieben Felder, Start (4,1), Ziel (1,4) (Zeile, Spalte, von oben links gezählt). Der Experte läuft den Weg
(4,1) → (3,1) → (2,1) → (2,2) → (1,2) → (1,3) → Ziel in sechs Schritten und erzielt $-5 + 9 = 4$.

* **Belohnung R = 0:** Alle Richtungen sind gleich gut, es gilt der kleinste Richtungsindex (Norden). Der Roboter läuft gegen Wand oder Regal und erreicht das Ziel nie: in den 32 Schritten des Horizonts $32 \\cdot (-1) = -32$, **Regret $4 - (-32) = 36$**.
* **Wahre Belohnung** ($-1$ außerhalb des Ziels, $0$ im Ziel): Für den Weg des Experten ist jede andere Richtung schlechter. Ein Feld mit $k$ Schritten bis zum Ziel hat auf dem Weg $V = -(1 + \\gamma + \\dots + \\gamma^{k-1})$.
  Läuft der Roboter statt weiterzugehen gegen eine Wand (er bleibt stehen), verliert er $V_{\\text{nächstes}} - V_{\\text{hier}} = \\gamma^{k-1}$. Im Startfeld ($k = 6$) ist das $\\gamma^5 = 0{,}99^5 \\approx 0{,}951$.
  Das ist genau die Zeile von Theorem 3 für dieses Feld und diese Richtung (der Unterschied der Q-Werte ist das $\\gamma$-Fache); `tests/test_algorithm.py` rechnet alle 18 Zeilen mit Brüchen nach.
* **Zurückgerechnet** aus dem einen Lauf (alle drei Regeln): Der Regret ist 0, die gefundene Belohnung hat im Ziel den Wert 1, auf den übrigen Feldern Werte zwischen −0,9 und −1 (Zahlen: README). Bei so wenig Feldern bleibt dem Verfahren wenig Spielraum: Der Weg ist der einzige, den der Experte kennt.
        """
    )

# --- Grenzen -----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Das Übergangsmodell ist bekannt** | Der Rückschluss rechnet mit den Übergangswahrscheinlichkeiten des Labyrinths (auch mit Rutschen); das Verhaltensklonen braucht sie nicht. Der Vergleich ist deshalb kein fairer Wettkampf. | – |
| **Eine Belohnung je Feld, keine Merkmale** | Hier gibt es für jedes Feld einen eigenen Wert; ob und wie die Quelle Merkmale behandelt, wurde nicht gelesen. | Nachfolger: Maximale Entropie |
| **Der Experte ist deterministisch und optimal für eine Belohnung** | Ist er es nicht (verrauscht, mehrere gleich gute Wege), gibt es unter Umständen keine erklärende Belohnung oder eine andere; nicht untersucht. | Nachfolger: Maximale Entropie |
| **λ und Regel wurden eingestellt** | Die Wahl von λ = 0,001 und des Mindestrands entstand in Probeläufen an einem Teil der 40 Labyrinthe; die Gegenprobe an anderen Labyrinthen steht in der README; die Messreihen auf den 40 Labyrinthen sind deshalb teilweise Einstellungsmenge. λ wurde nur für γ = 0,99 eingestellt. Das Fenster für λ ist schmal, seine Grenzen liegen zwischen den getesteten Werten. | – |
| **Die Alternation findet eine erklärende Belohnung** | Sie kann zyklieren (höchstens 40 Runden); die Spalte „Läufe erklärt“ zeigt, in wie vielen Labyrinthen sie es nicht tat, die Regel E erzwingt es. | – |
| **Ein Labyrinthtyp** | 10 × 10 mit 22 % Regalen (voreingestellt), γ = 0,99; Aussagen über andere Welten sind nicht gedeckt, Signifikanztests gibt es nicht. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind die Übergangsmatrizen $P_a$ (Zeile $s$: Wahrscheinlichkeiten der Folgezustände bei Aktion $a$), der Abzinsungsfaktor $\gamma = 0{,}99$ und Paare $(s, a)$ aus $N$ Läufen des Experten.
Gesucht ist eine Zustandsbelohnung $R \in \mathbb R^{\mathcal S}$, für die jede Aktion eines Paares optimal ist, und die Politik $\hat\pi$, die man mit ihr rechnet (gierig zu $Q^*$).

| Symbol | Bedeutung |
|---|---|
| $\mathcal S$, $S$ | Felder (Zustände), ihre Zahl |
| $P_a$ | Übergangsmatrix der Aktion $a$ |
| $P_\pi$ | Matrix mit Zeile $s$ aus $P_{\pi(s)}$ |
| $R$ | Belohnung je Zustand, $R(s)$ gilt, wenn man im Feld $s$ ist |
| $\gamma$ | Abzinsungsfaktor, 0,99 |
| $Q^*(s, a)$ | Wert der Aktion $a$ in $s$ unter optimalem Weiterspielen |

**Theorem 2 (Bellman-Optimalität).** $\pi$ ist optimal für $R$ genau dann, wenn $\pi(s) \in \arg\max_a Q^*(s, a)$ in jedem Zustand $s$, mit $Q^*(s, a) = R(s) + \gamma \sum_t P_a(s, t)\, V^*(t)$.

**Theorem 3 (Abschnitt 3.1 der Quelle, endlicher Zustandsraum).** $\pi \equiv a_1$ ist optimal genau dann, wenn für alle Aktionen $a \neq a_1$
$$(P_{a_1} - P_a)\,(I - \gamma P_{a_1})^{-1} R \;\succeq\; 0 .$$
Diese Demo wendet es zustandsweise an (Zeile $s$ mit den Übergängen der Aktion $\pi(s)$; die Aktionen sind dazu in jedem Zustand umbenannt, sodass $\pi(s)$ die erste ist). Zeile $s$ der Ungleichung ist $\big(Q^\pi(s, \pi(s)) - Q^\pi(s, a)\big)/\gamma \ge 0$ (mit $Q^\pi$ dem Wert der Aktion $a$ bei Weiterspielen nach $\pi$).
$R = 0$ und jede Konstante erfüllen alle Ungleichungen für jede Politik (Bemerkung der Quelle); gilt jede Ungleichung strikt, ist $\pi$ die einzige optimale Politik.

**Randsumme (Abschnitt 3.2 der Quelle, Heuristik).** Mit $t_s \le \big((P_{\pi}-P_a)(I-\gamma P_\pi)^{-1}R\big)_s$ für alle $a \ne \pi(s)$:
$$\max_{R,\,t}\ \sum_{s} t_s \;-\; \lambda \lVert R \rVert_1 \qquad \text{unter } |R_s| \le R_{\max} = 1 .$$
**Mindestrand (eigene Variante):** ein gemeinsames $t \le t_s$ für alle Zustände statt der Summe, also $\max\ t - \lambda \lVert R \rVert_1$.

**Alternation (Regel A, eigene Variante).** Die Zeilen und Ränder gelten nur in den Zuständen $\mathcal S_{\text{gesehen}}$ der Läufe; in den übrigen Zuständen steht die Politik der letzten Belohnung (Start $R = 0$). Nach jedem LP wird mit $Q^*$ geprüft,
ob alle Paare optimal sind; sonst folgt die nächste Runde (höchstens 40). **Regel E (eigene Variante):** nach der ersten Runde nehmen die Zeilen alle Zustände auf, und die Politik in den ungesehenen Zuständen ist gierig und klebrig zur letzten Belohnung;
dann sind die Paare für die neue Belohnung optimal.

**Dieselbe optimale Politik wie im Vehikel.** Die Belohnung der Stücke davor ($-1$ je Schritt, $+9$ bei Ankunft) und die Zustandsbelohnung ($-1$ außerhalb des Ziels, $0$ im Ziel) sind beide eine wachsende affine Funktion von $E[\gamma^\tau]$,
$\tau$ = Ankunftszeit: $-\tfrac{1-g}{1-\gamma} + 10\,g/\gamma$ mit $g = \gamma^{\tau}$ gegen $-\tfrac{1-g}{1-\gamma}$. Beide haben also dieselben optimalen Politiken (bis auf Gleichstände); die Messung dazu steht in der README.

**Literatur.** Ng und Russell (2000), „Algorithms for Inverse Reinforcement Learning“, ICML 2000. Die Inhalte stammen aus einer Lesung beim Planen der Demo (Abstract, Einleitung, Abschnitt 2 mit Theorem 1 und 2, Abschnitt 3 mit Unterabschnitten: Theorem 3, Randsumme, L1-Strafe); am Originaltext wurden sie nicht noch einmal gegengeprüft. Getestet ist die Mathematik, nicht der Wortlaut der Quelle.
Abschnitt 5 der Quelle (Rückschluss aus Trajektorien) und alles danach wurde nicht gelesen; Aussagen dazu werden nicht gemacht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

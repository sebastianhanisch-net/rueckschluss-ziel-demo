"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import bewertung as B
import rsz_constants as C
from labyrinth import AKTION_NAMEN, AKTION_PFEILE

# Untergrund: 0 freies Feld, 1 Regal, 2 nie erreichbare freie Zelle
_UNTERGRUND = [[0.0, "#f4f1ea"], [0.33, "#f4f1ea"], [0.33, C.COLOR_REGAL], [0.67, C.COLOR_REGAL], [0.67, C.COLOR_UNERREICHBAR], [1.0, C.COLOR_UNERREICHBAR]]
# Belohnung R(s) in [-1, 1]: hellrot (negativ), hell (null), hellgrün (positiv)
_BELOHNUNG = [[0.0, "#e8a49b"], [0.5, "#f7f4ee"], [1.0, "#8fc7bf"]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _schriftgroesse(lab) -> int:
    return 26 if lab.zeilen <= 6 else 22 if lab.zeilen <= 8 else 18 if lab.zeilen <= 10 else 15


def build_karte(lab, R, politik, aktion_experte, gesehen):
    """Karte des Labyrinths. Farbe des Feldes: die Belohnung R(s) (hellrot negativ, hell null, hellgrün positiv, fest zwischen −1 und 1); blauer Rahmen: das Feld steht in den Läufen des Experten;
    Pfeil: die Aktion der Politik, die zu dieser Belohnung gehört (grün wie der Experte, rot anders; bei R = 0 und jeder Konstante gilt der Gleichstand: Norden)."""
    S = lab.n_zustaende
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    untergrund = np.where(lab.wand, 1.0, 2.0)
    belohnung = np.full(lab.wand.shape, np.nan)
    for s, (r, c) in enumerate(lab.zellen):
        untergrund[r, c] = 0.0
        belohnung[r, c] = float(R[s])
    texte, farben, hover = [], [], []
    for s in range(S):
        zelle = f"Zelle ({ys[s] + 1}, {xs[s] + 1}), R = {R[s]:.3f}"
        if s == lab.ziel:
            texte.append("Z")
            farben.append(C.COLOR_RICHTIG)
            hover.append(zelle + " (Ziel)")
            continue
        a = int(politik[s])
        texte.append(AKTION_PFEILE[a])
        farben.append(C.COLOR_RICHTIG if a == int(aktion_experte[s]) else C.COLOR_FALSCH)
        hover.append(zelle + f": {AKTION_NAMEN[a]} (Experte: {AKTION_NAMEN[int(aktion_experte[s])]})" + (", steht in den Läufen" if gesehen[s] else ""))
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=untergrund, x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-0.5, zmax=2.5, colorscale=_UNTERGRUND, showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    fig.add_trace(go.Heatmap(z=belohnung, x=list(range(lab.spalten)), y=list(range(lab.zeilen)), zmin=-1, zmax=1, colorscale=_BELOHNUNG, showscale=False, hoverinfo="skip", xgap=2, ygap=2))
    beschr = [s for s in range(S) if gesehen[s]]
    if beschr:
        fig.add_trace(go.Scatter(x=[xs[s] for s in beschr], y=[ys[s] for s in beschr], mode="markers", name="steht in den Läufen",
                                 marker=dict(symbol="square-open", size=26 if lab.zeilen <= 6 else 24 if lab.zeilen <= 10 else 18, color=C.COLOR_PUNKT, line=dict(width=2)), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="text", text=texte, textfont=dict(size=_schriftgroesse(lab), color=farben), hovertext=hover, hoverinfo="text", showlegend=False))
    fig.add_trace(go.Scatter(x=[xs[lab.start]], y=[ys[lab.start]], mode="markers", name="Start", marker=dict(symbol="circle-open", size=14, color="#222222", line=dict(width=2)), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[-0.5, lab.spalten - 0.5], y=[-0.5, lab.zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.05), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


def _log_achse(fig, ns):
    fig.update_xaxes(title_text="Läufe des Experten N (logarithmische Achse)", type="log", tickvals=list(ns), ticktext=[str(n) for n in ns])


def build_kurve(zeilen, regel_name, markiere=None):
    """Regret im Mittel über die Labyrinthe gegen N: Verhaltensklonen (Tabelle) und Rückschluss. `zeilen` aus `rsz_evaluation.kurve`."""
    ns = [z["n"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=[z["klonen"] for z in zeilen], mode="lines+markers", name="Verhaltensklonen (Tabelle)", line=dict(color=C.COLOR_BC, width=3),
                             hovertemplate="N = %{x}: Regret %{y:.2f}<extra>Verhaltensklonen</extra>"))
    fig.add_trace(go.Scatter(x=ns, y=[z["rueck"] for z in zeilen], mode="lines+markers", name=f"Rückschluss ({regel_name})", line=dict(color=C.COLOR_RUECK, width=3),
                             hovertemplate="N = %{x}: Regret %{y:.2f}<extra>Rückschluss</extra>"))
    if markiere is not None:
        fig.add_vline(x=markiere, line_dash="dot", line_color="rgba(120,120,120,0.8)")
    _log_achse(fig, ns)
    fig.update_yaxes(title_text="Regret im Mittel", rangemode="tozero")
    return _base(fig)


def build_ausfaelle(zeilen, regel_name):
    """Ausfälle (Regret über der Schwelle) je Zahl der Läufe des Experten, von n Labyrinthen."""
    ns = [str(z["n"]) for z in zeilen]
    n = zeilen[0]["labyrinthe"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ns, y=[z["klonen_ausfall"] for z in zeilen], name="Verhaltensklonen", marker_color=C.COLOR_BC, hovertemplate="N = %{x}: %{y} Ausfälle<extra>Verhaltensklonen</extra>"))
    fig.add_trace(go.Bar(x=ns, y=[z["rueck_ausfall"] for z in zeilen], name=f"Rückschluss ({regel_name})", marker_color=C.COLOR_RUECK, hovertemplate="N = %{x}: %{y} Ausfälle<extra>Rückschluss</extra>"))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Läufe des Experten N", type="category")
    fig.update_yaxes(title_text=f"Ausfälle (von {n} Labyrinthen; Regret über {B.AUSFALL_SCHWELLE:.0f})", range=[0, n])
    return _base(fig)

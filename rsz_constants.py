"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

GROESSE_MIN, GROESSE_MAX, DEFAULT_GROESSE = 4, 12, 10        # Kantenlänge des quadratischen Rasters
REGAL_MIN, REGAL_MAX, DEFAULT_REGAL = 10, 35, 22              # Wahrscheinlichkeit je Feld, ein Regal zu sein, in Prozent
SEED_MAX, DEFAULT_SEED = 999999, 55                           # Zufalls-Seed des Standardfalls (Wahl: tests/test_claims.py)
RUTSCHEN_MIN, RUTSCHEN_MAX, DEFAULT_RUTSCHEN = 0, 20, 10     # Rutschwahrscheinlichkeit p in Prozent
N_MIN, N_MAX, DEFAULT_N = 1, 55, 3                            # Läufe des Experten, aus denen die Belohnung zurückgerechnet wird

# Regel als Index (damit der Permalink eine Zahl ist). Alternation, Mindestrand und Regel E sind eigene Varianten (nicht aus der Quelle), nur die Randsumme mit L1-Strafe folgt Abschnitt 3.2 von Ng und Russell (2000).
#   0 A Mindestrand: Zeilen und Ränder nur in gesehenen Zuständen, Politik in ungesehenen Zuständen gierig zur letzten Belohnung (Alternation); maximiert den KLEINSTEN Rand (Hauptregel)
#   1 A Randsumme:   dasselbe, maximiert die SUMME der Ränder minus λ · ||R||₁ (die Heuristik aus Abschnitt 3.2 der Quelle, hier mit Alternation)
#   2 E Mindestrand: zusätzlich Zeilen in allen Zuständen (die Belohnung erklärt die Läufe, in allen gemessenen Fällen)
REGEL_MIN, REGEL_MAX, DEFAULT_REGEL = 0, 2, 0
REGEL_NAMEN = ("A · Mindestrand", "A · Randsumme (Quelle)", "E · Mindestrand, erzwungen")
REGEL_KURZ = ("A Mind", "A Summe", "E Mind")
REGEL_ART = ("mind", "rand", "mind")                          # Zielfunktion des LP
REGEL_VERFAHREN = ("alternation", "alternation", "erzwungen")  # Alternation (Regel A) oder erzwungen erklärend (Regel E)

# λ als Index: 0, 0,001, 0,01, 0,1 (nur für γ = 0,99 eingestellt, für andere γ nicht untersucht)
LAMBDAS = (0.0, 0.001, 0.01, 0.1)
LAM_MIN, LAM_MAX, DEFAULT_LAM = 0, 3, 1

NS = (1, 3, 8, 21, 55)                                        # Läufe des Experten in den Kurven und Tabellen
SWEEP_SEEDS = tuple(range(100000, 100040))                    # feste Labyrinthe der Messreihen (dieselben wie in Stück 4): nie ein einzelner Seed als Befund
PRUEF_SEEDS = tuple(range(200000, 200040))                    # neue Labyrinthe zur Gegenprobe von λ und Regel (nicht zum Einstellen benutzt)
DEMO_SEED_VERSATZ = 1_000_000                                 # die Läufe des Experten ziehen aus Zufalls-Seed + Versatz (derselbe Strom wie in den Stücken 1 bis 4)
ZUFALL_VERSATZ = 3_000_000                                    # die zufälligen Zielfunktionen der Belohnung „zufällig erklärend“
ZUFALL_JE_LABYRINTH = 5                                       # zufällig erklärende Belohnungen je Labyrinth in der Messreihe
KONSTANTE = 0.5                                               # die konstante Belohnung der Zeile „konstant“
MAX_RUNDEN = 40                                               # Alternation: höchstens so viele Runden

# Vorher festgelegte Regel der Einstufung (D3): „besser“, wenn der Regret des Rückschlusses unter dieser Zahl mal dem des Verhaltensklonens liegt; „schlechter“ über dem Kehrwert
BESSER_FAKTOR = 0.5
SCHLECHTER_FAKTOR = 2.0

COLOR_RICHTIG = "#2F6B65"
COLOR_FALSCH = "#C0392B"
COLOR_RUECK = "#2F6B65"
COLOR_BC = "#4c78a8"
COLOR_REGAL = "#8d6e63"
COLOR_UNERREICHBAR = "#cfcfcf"
COLOR_PUNKT = "#2c5aa0"                                       # Feld steht im Datensatz (Markierung)

# Kleiner Fall: 4 x 4, 7 erreichbare Felder (ein Gang), ohne Rutschen (Seed wie in Stück 3 und 4)
KLEIN_GROESSE, KLEIN_REGAL, KLEIN_SEED = 4, 25, 422

PRESETS = {
    "Standardfall: Teilwissen, Mindestrand": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 3, "regel": 0, "lam": 1,
    },
    "Randsumme der Quelle: dieselben Läufe": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 10, "n": 3, "regel": 1, "lam": 1,
    },
    "Ohne Rutschen: ein Lauf": {
        "groesse": DEFAULT_GROESSE, "regal": DEFAULT_REGAL, "seed": DEFAULT_SEED, "rutschen": 0, "n": 1, "regel": 0, "lam": 1,
    },
    "Kleiner Fall (7 Felder)": {
        "groesse": KLEIN_GROESSE, "regal": KLEIN_REGAL, "seed": KLEIN_SEED, "rutschen": 0, "n": 1, "regel": 0, "lam": 1,
    },
}
PRESET_HELP = {
    "Standardfall: Teilwissen, Mindestrand": "Aus drei Läufen des Experten (10 % Rutschen, 19 Felder gesehen) rechnet der Mindestrand eine Belohnung zurück. In diesem Labyrinth liegt der Regret bei 0,02, "
                                             "Verhaltensklonen aus denselben Läufen hat 6,68, die Belohnung R = 0 (sie erklärt dieselben Läufe) 69,93. Ein einzelnes Labyrinth; über 40 Labyrinthe steht es in der README.",
    "Randsumme der Quelle: dieselben Läufe": "Dieselben drei Läufe, aber die Randsumme (Heuristik aus Abschnitt 3.2 der Quelle, hier mit Alternation): In diesem Labyrinth findet sie nach 40 Runden keine Belohnung, "
                                             "die die Läufe erklärt, und die Politik hat Regret 22,63. Über 40 Labyrinthe steht der Vergleich der Regeln in der README.",
    "Ohne Rutschen: ein Lauf": "Ohne Rutschen läuft der Experte immer denselben Weg: Ein Lauf zeigt alle Felder, die er je zeigen würde. In diesem Labyrinth haben Rückschluss und Verhaltensklonen Regret 0.",
    "Kleiner Fall (7 Felder)": "Ein Gang aus 7 Feldern, ohne Rutschen, ein Lauf: Die Belohnung R = 0 erklärt den Weg ebenfalls und gibt Regret 36, die zurückgerechnete Belohnung Regret 0. Von Hand nachrechenbar (Beispiel unten).",
}

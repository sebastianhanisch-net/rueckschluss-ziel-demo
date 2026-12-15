# Rückschluss aufs Ziel: Welche Belohnung steckt hinter dem Verhalten? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-rueckschluss-ziel-demo.streamlit.app/)**

Siebtes Stück der Reihe „Imitation Learning: Lernen aus Demonstrationen“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Das Vehikel ist dasselbe **Lagerroboter-Labyrinth** mit demselben Experten (Value Iteration) wie in den Stücken davor. Dort hat der Lerner das Verhalten des Experten nachgeahmt (Verhaltensklonen, DAgger).
Hier fragt die Demo umgekehrt: **Welche Belohnung je Feld erklärt die beobachteten Läufe?** Mit ihr rechnet man die Politik selbst aus (inverses Verstärkungslernen, Ng und Russell 2000).
Die Frage: Trägt der Umweg über das Ziel, wenn der Experte nur einen Teil der Felder zeigt, und wie wählt man unter den vielen Belohnungen, die dasselbe Verhalten erklären?

## Warum dieses Problem

Zu **jedem** Verhalten gibt es Belohnungen, die es erklären: Die Belohnung R = 0 erklärt jede Politik, ebenso jede Konstante (Bemerkung bei Theorem 3 der Quelle). Im Labyrinth ist die Folge sichtbar: Mit R = 0 läuft der Roboter gegen die Wand, der Regret
liegt bei 66,58 bis 71,80 (Mittel über 40 Labyrinthe). „Erklärt die Läufe“ ist also keine Güte. Die Demo misst, was eine **Auswahlregel** (hier: ein lineares Programm über den Rand der Optimalität) aus dem Teilwissen macht, und vergleicht es mit dem Verhaltensklonen aus denselben Läufen.
Kernbotschaft, mit ihren Voraussetzungen: **Die Mindestrand-Regel mit L1-Strafe λ = 0,001 liegt bei wenig Läufen (N = 1 bis 21, Rutschen 10 % und 20 %) in diesen Labyrinthen im Mittel unter dem Regret des Verhaltensklonens**, bei N = 8 und 21 knapp und mit gleich vielen oder mehr Ausfällen als das Klonen (4 gegen 3 und 1 gegen 0 bei Rutschen 10 %).
Die Randsumme der Quelle liegt bei N = 1 im Mittel ebenfalls unter dem Klonen (7,46 gegen 11,16), aber nicht unter der Hälfte („besser“ nach der festen Regel); ab N = 3 liegt sie über dem Klonen. Die erzwungene Vervollständigung liegt in jedem N über dem Klonen.
Der Vorsprung ist an λ und die Regel gebunden und gilt auf neuen Labyrinthen (Seeds 200000 bis 200039) wieder, bei Rutschen 10 % und 20 %.

## Modell

* **Labyrinth, Experte, Regret:** wie in den Stücken davor (Raster 4 bis 12, Regalanteil 10 bis 35 % (Standard 22 %), Rutschen 0 bis 20 % (Standard 10 %), Abzinsung γ = 0,99, Horizont *T* = 4 · (Zeilen + Spalten) = 80 im 10 × 10-Raster; der Experte rechnet Value Iteration,
  bei Gleichstand gilt der kleinste Richtungsindex (Norden, Osten, Süden, Westen)). Die Module `labyrinth.py`, `experte.py`, `lerner.py` und `bewertung.py` sind Kopien der gemeinsamen Vehikel-Module. Rückgabe und Regret sind exakt aus Zustandsverteilungen gerechnet; „Ausfall“ heißt Regret über 5 (Messkonvention der Linie).
* **Eine Belohnung je Feld** *R*(*s*) (keine Merkmale), das Ziel hat auch eine. Zu *R* gehört die optimale Politik (Policy Iteration auf *Q*\*), der Regret der Politik wird mit der wahren Belohnung des Vehikels bewertet (−1 je Schritt, +9 bei Ankunft).
  Dass die Zustandsbelohnung der Demo (−1 außerhalb des Ziels, 0 im Ziel) dieselbe optimale Politik hat wie die des Vehikels, folgt aus der Rechnung unten und ist in 40 von 40 Labyrinthen bei Rutschen 0, 10 und 20 % gemessen.
* **Theorem 3 (Quelle, Abschnitt 3.1):** Die Politik π ist für *R* genau dann optimal, wenn für alle Aktionen *a* ≠ π(*s*) die Ungleichung (P_π − P_a)(I − γ P_π)⁻¹ *R* ⪰ 0 gilt. Die Demo wendet sie **zustandsweise** an (Zeile *s* mit den Übergängen der Aktion π(*s*));
  das stimmt mit der Prüfung über *Q*\* überein (Test unten), ob es der Wortlaut der Quelle ist, wird nicht behauptet. Die Zeile ist (*Q*^π(*s*, π(*s*)) − *Q*^π(*s*, *a*)) / γ.
* **Drei Auswahlregeln** (`rsz_algorithm.py`; ein lineares Programm mit `scipy.optimize.linprog`, HiGHS): *Mindestrand*: maximiere den kleinsten Rand minus λ · ‖*R*‖₁ unter |*R*| ≤ 1; *Randsumme*: maximiere die Summe der Ränder minus λ · ‖*R*‖₁ (die Heuristik aus Abschnitt 3.2 der Quelle).
  Beide mit **Alternation** (Zeilen nur auf den gesehenen Feldern, auf den übrigen gilt die Politik der letzten Belohnung, höchstens 40 Runden). **E**: Mindestrand mit erzwungener Vervollständigung (nach Runde 1 Zeilen auf allen Feldern, 4 Runden).
  **Die Alternation, der Mindestrand und die Regel E sind eigene Varianten, nicht aus der Quelle**; nur die Randsumme mit L1-Strafe folgt Abschnitt 3.2.
* **Verhaltensklonen** als Vergleich: die Tabelle aus denselben Läufen (wie in den Stücken davor). Die Läufe stammen aus dem Zufallsstrom Zufalls-Seed + 1 000 000, ein kleineres *N* nimmt die ersten Läufe (die Datensätze wachsen ineinander).
* **Einstufung** (eine feste Regel dieser Demo, kein Test): Rückschluss „besser“, wenn sein mittlerer Regret unter der Hälfte des Regrets des Verhaltensklonens liegt, „schlechter“ über dem Doppelten, sonst „gleichauf“.
* Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App; den Port 9597 nutzt nur der lokale Start (siehe unten).

### Warum beide Belohnungen dieselbe Politik haben

Mit *τ* der Ankunftszeit und *g* = E[γ^τ] ist die Rückgabe des Vehikels (−1 je Schritt, +9 bei Ankunft) gleich −(1 − *g*)/(1 − γ) + 10 *g*/γ, die der Zustandsbelohnung (−1 außerhalb des Ziels, 0 im Ziel) gleich −(1 − *g*)/(1 − γ).
Beide wachsen mit *g*, eine Politik mit größerem *g* ist also unter beiden besser: bis auf Gleichstände dieselben optimalen Politiken. Gemessen: Die Politik aus der wahren Zustandsbelohnung stimmt in 40 von 40 Labyrinthen bei Rutschen 0, 10 und 20 % mit der des Experten überein.

## Methodik

* **Messbasis:** 40 feste Labyrinthe (10 × 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), Mittel des Regrets über die Labyrinthe, *N* = 1, 3, 8, 21, 55 (die ersten *N* Läufe), λ = 0,001, wenn nichts anderes steht.
* **Zufallsquelle SplitMix64** (`rsz_rng.py`, eigene Implementierung): ein Zufalls-Seed liefert nach Bauart (Ganzzahlarithmetik) auf jeder Plattform dieselben Labyrinthe und Läufe; unter Linux ist das noch nicht gelaufen.
* **Einstellung und Gegenprobe:** λ und die Regel wurden in Probeläufen an einem Teil der 40 Labyrinthe (Seeds 100000 bis 100039) eingestellt. **Die Gegenprobe läuft auf 40 neuen Labyrinthen** (Seeds 200000 bis 200039), die dafür nicht benutzt wurden; beide Mengen stehen unten. Die Hauptmessung auf den ersten 40 Labyrinthen ist deshalb teilweise Einstellungsmenge; unabhängig ist nur die Gegenprobe.
* **Theorem 3 gegen Bellman-Optimalität** (Test), **gegen Aufzählung aller Politiken** (im Gang aus sieben Feldern), die LP-Lösung gegen zufällige zulässige Punkte und gegen zwei Löser (HiGHS-Simplex und HiGHS-Innere-Punkte).
* **Literatur:** Ng und Russell (2000), „Algorithms for Inverse Reinforcement Learning“, ICML 2000. Die Inhalte stammen aus einer Lesung beim Planen der Demo: Abstract, Einleitung, Abschnitt 2 (Theorem 1 und 2) und Abschnitt 3 mit seinen Unterabschnitten (Theorem 3, Randsumme, L1-Strafe).
  Am Originaltext wurden sie nicht noch einmal gegengeprüft (eine unabhängige Prüfung konnte das PDF nicht lesen); **getestet ist die Mathematik, nicht der Wortlaut der Quelle.** Abschnitt 5 (Rückschluss aus Trajektorien) und alles danach wurde nicht gelesen;
  es wird dazu nichts behauptet. Die Theoremnummern sind die der ICML-Fassung.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen stammen aus `tests/test_claims.py`, `tests/test_algorithm.py`, `tests/test_literatur_ng_russell.py` und `tests/test_presets.py`. „Regret (Ausfälle)“; *N* = 1 / 3 / 8 / 21 / 55; „Klonen“ = Verhaltensklonen mit der Tabelle; „A Mind“ = Alternation mit Mindestrand; „A Summe“ = Alternation mit der Randsumme; „E Mind“ = Mindestrand, erzwungen.

| Frage | Befund | Test |
|---|---|---|
| Was macht R = 0? | Erklärt jede Politik; Regret im Mittel 71,80 (Rutschen 0 %), 69,62 (10 %), 66,58 (20 %), **in 40 von 40 Labyrinthen ein Ausfall**. Die wahre Belohnung (−1 außerhalb, 0 im Ziel) und „nur Ziel“ (1 im Ziel, sonst 0) haben dagegen Regret 0 in 40 von 40, die Politik der wahren Belohnung ist die des Experten. | `test_belohnung_null_hat_in_jedem_labyrinth_einen_ausfall_und_die_wahre_belohnung_nie` |
| Wie groß ist die Menge der Belohnungen, die den ganzen Experten erklären? | Im Gang aus sieben Feldern (18 Zeilen) erklären **13,3 %** der gleichverteilt in [−1, 1] gezogenen Belohnungen (39 813 von 300 000) die Politik, mit 10 % Rutschen 13,8 % (41 326 von 300 000). Im 10 × 10-Labyrinth (Seeds 100000 bis 100002, 73, 79 und 84 Felder, 216, 234 und 249 Zeilen) **keine von 200 000 Ziehungen**; das Volumen ist dort so klein, dass Ziehen es nicht trifft, nicht null. | `test_anteil_gleichverteilter_belohnungen_die_den_ganzen_experten_erklaeren` |
| Stimmt Theorem 3 (zustandsweise) mit der Bellman-Optimalität überein? | In 648 Belohnungen (12 Labyrinthe × 54, 106 erklärende) in 0 Abweichungen; im Gang gegen die Aufzählung aller 4096 Politiken mit 3000 Zufallsziehungen: strikt erfüllt ⇒ einzige optimale Politik. R = 0 und jede Konstante erklären jede Politik. | `test_theorem_3_stimmt_mit_der_bellman_optimalitaet_ueberein_auf_zehn_mal_zehn`, `test_theorem_3_gegen_aufzaehlung_aller_politiken_im_gang`, `test_belohnung_null_und_jede_konstante_erklaeren_jede_politik` |
| Teilwissen, Rutschen 10 %: A Mind gegen Klonen | **Klonen** 11,16 (38) / 5,08 (16) / 3,00 (3) / 1,22 (0) / 0,35 (0); **A Mind** 3,76 (6) / 0,72 (2) / 0,97 (4) / 0,58 (1) / 0,22 (0), Läufe erklärt in 40 / 38 / 39 / 39 / 39 von 40 Labyrinthen. Einstufung: besser, besser, besser, besser, gleichauf (bei *N* = 8 und 21 knapp: 0,97 gegen 3,00 und 0,58 gegen 1,22, mit 4 gegen 3 und 1 gegen 0 Ausfällen). | `test_teilwissen_rutschen_10_verhaltensklonen_und_die_drei_regeln` |
| … die Randsumme der Quelle und die erzwungene Regel | **A Summe** 7,46 (8) / 7,10 (6) / 13,23 (9) / 8,46 (6) / 7,97 (6), Läufe erklärt in nur 29 / 29 / 28 / 28 / 27 Labyrinthen (gleichauf, gleichauf, dann schlechter). **E Mind** 20,76 (33) / 10,80 (24) / 15,05 (22) / 7,37 (6) / 2,59 (1), erklärt in 40 von 40 (gleichauf, dann schlechter). | dieselbe |
| Rutschen 20 % (A Mind) | Klonen 19,31 (40) / 7,85 (32) / 3,64 (8) / 1,07 (0) / 0,36 (0); A Mind 8,38 (12) / 1,47 (5) / 1,40 (4) / 0,45 (1) / 0,13 (0), in jedem *N* „besser“ nach der festen Regel (bei *N* = 21 und 55 sind die Unterschiede absolut klein). | `test_teilwissen_rutschen_20_mindestrand` |
| Ohne Rutschen, ein Lauf | Klonen 0,00 (0). A Mind 0,05 (0), die Läufe sind in 36 von 40 Labyrinthen erklärt; A Summe 21,90 (12), erklärt in 7 von 40; E Mind 1,80 (1), erklärt in 40. Ohne Rutschen zeigt ein Lauf alle Felder, die er zeigen würde: dort ist Klonen nicht zu schlagen. | `test_teilwissen_ohne_rutschen_ein_lauf` |
| λ (A Mind, Rutschen 10 %, *N* = 1 / 8 / 21) | λ = 0 (ohne Strafe, Auswahl unter den fast optimalen Belohnungen mit festen Zufallsgewichten, siehe unten): 68,12 (40) / 69,63 (40) / 69,39 (40); **λ = 0,001: 3,76 (6) / 0,97 (4) / 0,58 (1)**; λ = 0,01: 5,60 (8) / 2,07 (2) / 0,16 (0); λ = 0,1: 27,81 (16) / 48,83 (28) / 59,23 (34). **Das Fenster ist schmal:** an den vier getesteten Werten sind 0,001 und 0,01 gut, 0 und 0,1 schlecht; die Grenzen liegen dazwischen und sind unscharf (Zwischenwerte: die Zeile darunter). Läufe erklärt bei λ = 0: 1 / 0 / 0 von 40, bei 0,1: 40 von 40. **λ = 0 hängt an der Auswahl unter den fast optimalen Belohnungen:** Ohne Strafe hat das LP viele (fast) gleich gute Lösungen, und welche man nimmt, entscheidet. Hier wird eine zweite Stufe gerechnet: Der Zielwert darf um 0,001 sinken, unter diesen Belohnungen gewinnt die mit dem kleinsten festen Zufallsgewicht w · R (Seed 4000000). Mit anderen Gewichten (Seeds 5000000 und 6000000) liegt der Rückschluss ebenfalls bei 69,30 (40) / 69,63 (40) / 69,60 (40) und 67,88 (39) / 67,84 (39) / 64,62 (38). Wählt man stattdessen unter den fast optimalen die mit der kleinsten Summe der Beträge von R (Grenzwert λ → 0+), ist das Ergebnis gut: 4,11 (7) / 2,50 (3) / 3,99 (3), Klonen 11,16 (38) / 3,00 (3) / 1,22 (0); in der neuen Menge 2,68 (5) / 1,51 (5) / 0,36 (0) gegen 15,55 / 3,32 / 1,10. „λ = 0 ist schlecht“ heißt also: schlecht bei einer Auswahl ohne Vorliebe, nicht schlecht bei jeder Auswahl; die L1-Strafe wirkt hier als Auswahl der kleinen Belohnung. | `test_das_lambda_fenster_der_regel_a_mindestrand`, `test_lambda_null_haengt_an_der_auswahl_unter_den_fast_optimalen_belohnungen` |
| λ zwischen den Gitterpunkten (A Mind, Rutschen 10 %, *N* = 1 / 8 / 21; erste 40 Labyrinthe, dann die neuen 40) | λ = 0,0001: 4,46 (11) / 6,05 (6) / 3,18 (4), dann 6,89 (6) / 1,49 (3) / 2,10 (1); λ = 0,003: 5,73 (9) / 0,37 (1) / 0,22 (0), dann 4,29 (4) / 0,42 (0) / 0,28 (0); λ = 0,03: 3,08 (7) / 0,06 (0) / 1,86 (1), dann 6,21 (6) / 0,42 (1) / 0,16 (0). Das Klonen hat 3,00 und 1,22 (erste Menge) bzw. 3,32 und 1,10 (neue Menge) bei *N* = 8 und 21. Bei 0,0001 liegt der Rückschluss bei *N* = 21 in beiden Mengen und bei *N* = 8 in der ersten Menge über dem Klonen, bei 0,03 bei *N* = 21 in der ersten Menge über dem Klonen, in der neuen darunter; 0,003 ist in beiden Mengen bei *N* = 8 und 21 „besser“. | `test_lambda_zwischen_den_gitterpunkten_die_grenzen_des_fensters_sind_unscharf` |
| **Gegenprobe auf neuen Labyrinthen (Seeds 200000 bis 200039), Rutschen 10 %** | Klonen 15,55 (38) / 5,18 (18) / 3,32 (6) / 1,10 (0) / 0,29 (0); A Mind 2,54 (4) / 0,84 (1) / 0,89 (3) / 0,38 (0) / 0,16 (0), erklärt 39 / 39 / 39 / 39 / 40 (besser, besser, besser, besser, gleichauf); A Summe 13,86 (10) / 15,29 (11) / 11,18 (7) / 4,56 (4) / 4,14 (3), erklärt 23 / 23 / 27 / 30 / 32 (gleichauf, dann schlechter). **Der Befund trägt auf den neuen Labyrinthen.** | `test_gegenprobe_neue_labyrinthe_rutschen_10` |
| **Gegenprobe auf neuen Labyrinthen, Rutschen 20 % (A Mind)** | Klonen 23,20 (40) / 8,48 (37) / 3,81 (7) / 1,21 (0) / 0,33 (0); A Mind 6,48 (10) / 1,84 (4) / 0,92 (1) / 0,48 (0) / 0,12 (0), erklärt 37 / 39 / 38 / 39 / 39, in jedem *N* „besser“ nach der festen Regel. | `test_gegenprobe_neue_labyrinthe_rutschen_20` |
| Gegenprobe: ohne Rutschen und λ | Ohne Rutschen, ein Lauf: Klonen 0,00, A Mind 0,00 (erklärt 36 von 40), A Summe 25,30 (14), erklärt 10 von 40. λ (A Mind, *N* = 1 / 8 / 21): λ = 0: 66,93 (39) / 68,02 (39) / 66,10 (38); λ = 0,001: 2,54 (4) / 0,89 (3) / 0,38 (0); **λ = 0,01: 5,13 (5) / 0,65 (2) / 0,18 (0)**; λ = 0,1: 22,29 (15) / 49,07 (28) / 54,26 (31). Bei *N* = 8 und 21 ist λ = 0,01 hier besser als 0,001, bei *N* = 1 schlechter: 0,001 und 0,01 bleiben an diesen Werten gut, ein Optimum steht nicht fest. | `test_gegenprobe_neue_labyrinthe_ohne_rutschen_und_lambda_fenster` |
| Ganze Politik als Eingabe | Der Experte zeigt alle Felder: Randsumme, λ = 0,001: Rutschen 0 %: Regret 66,40 (37 Ausfälle, 0 von 40 mit derselben Politik wie der Experte); Rutschen 10 %: 0,39 (1 Ausfall, größter Regret 15,23, 9 von 40 gleich). Mindestrand λ = 0,001: Rutschen 0 %: 16,20 (9, 31 gleich), Rutschen 10 %: 0,00 (0, 40 gleich); λ = 0: Rutschen 0 %: 16,20 (9, 31 gleich), Rutschen 10 %: 0,00 (40 gleich). **Auch die ganze Politik zu kennen, macht diese Auswahlregeln (Randsumme, Mindestrand) nicht zu einem sicheren Weg zum Experten, wenn bei Gleichstand der kleinste Index gilt**: Ohne Rutschen trifft ihn die Randsumme in keinem, der Mindestrand in 31 von 40 Labyrinthen. | `test_ganze_politik_als_eingabe` |
| Wählt man irgendeine erklärende Belohnung? | Je Labyrinth fünf zufällig erklärende Belohnungen (zufällige lineare Zielfunktion über Kegel ∩ [−1, 1]^S für die gewählte Vervollständigung wie E, λ = 0; Stichprobe von Ecken dieser Menge, keine Gleichverteilung über alle erklärenden Belohnungen), Rutschen 10 %, 200 Versuche, alle erklärend: *N* = 1: Regret 63,26 (Median 67,77, Maximum 70,18, 200 Ausfälle), *N* = 8: 53,94 (61,19; 70,13; 199), *N* = 21: 45,43 (49,21; 69,95; 194). **Zu jedem Verhalten gibt es sehr schlechte Erklärungen**: Die Auswahlregel entscheidet. | `test_zufaellig_erklaerende_belohnungen_rutschen_10` |
| Löser | HiGHS-Simplex und HiGHS-Innere-Punkte geben in 40 von 40 Labyrinthen dieselbe Politik (A Mind: 38 von 40 erklärt, A Summe: 29; Rutschen 10 %, *N* = 3). Auf anderen Plattformen und scipy-Versionen nicht geprüft. | `test_simplex_und_innere_punkte_geben_in_jedem_labyrinth_dieselbe_politik` |
| Standardfall der App (A Mind, Seed 55, 83 Felder, Rutschen 10 %, 3 Läufe, 63 Paare auf 19 Feldern) | Regret **0,02** (Rückgabe des Experten −10,07, der Politik aus der Belohnung −10,09, 4 Runden, erklärt), Klonen 6,68, R = 0 69,93, eine zufällig erklärende Belohnung 60,62. Mit acht Läufen (170 Paare auf 23 Feldern): A Mind 0,02, A Summe 0,01 (8 Runden), Klonen 5,18. | `test_der_standardfall_gegen_die_bewertung_des_experten`, `test_derselbe_seed_55_mit_acht_laeufen_und_mit_den_anderen_regeln` |
| Preset „Randsumme der Quelle“ (Seed 55, drei Läufe) | A Summe: nach 40 Runden **keine** Belohnung, die die Läufe erklärt, Regret 22,63; E Mind in demselben Labyrinth 3,46. Ein einzelnes Labyrinth: über die 40 steht die Tabelle oben. | `test_jedes_preset_rechnet_und_die_help_texte_nennen_die_gemessenen_zahlen`, `test_derselbe_seed_55_mit_acht_laeufen_und_mit_den_anderen_regeln` |
| Kleiner Fall (4 × 4, Seed 422, 7 Felder, ein Lauf, ohne Rutschen) | Experte −5 + 9 = 4 in sechs Schritten. R = 0: Regret 36 (Horizont 32). Zurückgerechnet (alle drei Regeln): Regret 0; Belohnung im Ziel 1, auf den übrigen Feldern zwischen −1 und −0,9; 1, 1 und 4 Runden. Wahre Belohnung und „nur das Ziel“: Regret 0. Die Zeile von Theorem 3 im Startfeld (6 Schritte bis zum Ziel) ist γ⁵ = 0,99⁵ ≈ 0,951; alle 18 Zeilen gegen Brüche gerechnet. | `test_theorem_3_zeilen_gegen_bruchrechnung_fuer_die_wahre_belohnung`, `test_belohnung_null_laesst_den_roboter_gegen_die_wand_laufen_regret_36`, `test_rueckschluss_aus_dem_einen_lauf_findet_eine_erklaerende_belohnung_mit_regret_0` |

## Ehrliche Grenzen

* **Kein fairer Wettkampf.** Der Rückschluss rechnet mit den Übergangswahrscheinlichkeiten des Labyrinths (auch mit Rutschen), das Verhaltensklonen braucht sie nicht. Der Vorsprung bei wenig Läufen geht mit der Kenntnis des Modells einher; nicht getrennt untersucht ist, wie viel davon an der Modellkenntnis und wie viel an der Auswahlregel (L1-Strafe, Mindestrand) liegt.
* **Eine Belohnung je Feld, keine Merkmale.** Ob und wie die Quelle Merkmale behandelt, wurde nicht gelesen; das gehört zum Nachfolger (Maximale Entropie).
* **Deterministischer Experte, optimal für eine Belohnung.** Ein verrauschter Experte oder mehrere gleich gute Wege sind nicht untersucht; dann gibt es unter Umständen keine oder eine andere erklärende Belohnung.
* **λ und die Regel sind eingestellt.** Die Wahl λ = 0,001 und des Mindestrands entstand in Probeläufen an einem Teil der 40 Labyrinthe; die Gegenprobe an 40 neuen Labyrinthen stützt den Befund; die Hauptmessung ist deshalb teilweise Einstellungsmenge, unabhängig ist nur die Gegenprobe. Ein Optimum für λ steht nicht fest: Das Fenster ist schmal, 0,001 und 0,01 sind an den getesteten Werten gut, seine Grenzen sind unscharf. λ wurde nur für γ = 0,99 eingestellt; für andere γ ist die Wahl nicht untersucht.
* **Eigene Varianten.** Alternation, Mindestrand und Regel E stammen nicht aus der Quelle. Dass die **Randsumme der Quelle** hier schlecht abschneidet, gilt für diese Alternation, diese Labyrinthe und diese Zielgrößen; ob die Quelle selbst es anders löst (Abschnitt 5 wurde nicht gelesen), ist nicht gesagt.
* **Die Alternation kann zyklieren** (höchstens 40 Runden); wo sie keine erklärende Belohnung findet, steht die Spalte „Läufe erklärt“ unter der Zahl der Labyrinthe, und der Regret dieser Fälle geht in das Mittel ein.
* **Zahlen gelten für 10 × 10, 22 % Regale, γ = 0,99.** Signifikanztests gibt es nicht; die Mittel über 40 Labyrinthe haben je nach *N* große Streuung (siehe Ausfälle).
* **Ursachen sind Hypothesen.** Warum λ = 0,1 schlecht abschneidet (zu starke Strafe), ist eine Vermutung, nicht untersucht. λ = 0 ist untersucht (Zeile λ-Fenster): Das Ergebnis hängt an der Auswahl unter den fast optimalen Belohnungen, nicht am Wert 0 allein; warum die kleinste Norm hier so viel besser auswählt als zufällige Gewichte, ist eine Vermutung (kleine Beträge von R lassen Zustände ohne Daten nahe der Belohnung 0), nicht untersucht.
* **Solver:** HiGHS in `scipy.optimize.linprog`. Bei λ = 0 nannte der Löser ohne die zweite Stufe je nach scipy-Version, Methode und Plattform eine andere Ecke der (dünnen) Menge der optimalen Belohnungen: In der Linux-CI (Python 3.12, scipy 1.18.1) wichen die früheren λ = 0-Zahlen deutlich ab (zum Beispiel 11,30 statt 14,74 bei *N* = 8), und HiGHS-Simplex und Innere Punkte nannten verschiedene Ecken. Darum die zweite Stufe (Zielwert darf um 0,001 sinken, feste Zufallsgewichte als Auswahl): Sie hängt nicht mehr von der Löser-Toleranz 1e-7 ab. Von Hand nachgerechnet (nicht als Test): scipy 1.16.3, 1.17.1 und 1.18.1 unter Windows mit Python 3.14, je mit `highs`, `highs-ds` und `highs-ipm`, 12 Labyrinthe × *N* = 1 / 8 / 21 bei λ = 0: gleiche Regrets bis auf drei Stellen. Scipy-Versionen vor `1.16` und Linux sind lokal nicht geprüft; die Zahlen für λ > 0 hängen weiter am Löser (in der Linux-CI stimmen sie überein).

## Verifikation

Die Suite hat 114 Tests (`pytest --collect-only -q tests`); sie wurde unter Windows mit Python 3.14 ausgeführt. Die Linux-CI läuft mit Python 3.12 und ist noch nicht gelaufen.

* **Kern gegen Handrechnung** (`tests/test_algorithm.py`): der Gang aus sieben Feldern mit Brüchen (alle 18 Zeilen von Theorem 3, γ^(*k*−1) und die Zeile im Startfeld, Konstanten erklären jede Politik, R = 0 gibt Regret 36, die drei Regeln finden eine Belohnung mit Regret 0).
* **Orakel** (`tests/test_oracle_rueckschluss.py`): *Q*\* gegen Value Iteration, Theorem 3 gegen Aufzählung aller 4096 Politiken, die LP-Lösung gegen zufällige zulässige Punkte, Simplex gegen Innere-Punkte, die Regel E erfüllt Theorem 3 in allen Zeilen.
* **Literatur** (`tests/test_literatur_ng_russell.py`): Theorem 3 gegen Bellman-Optimalität (648 Belohnungen), Konstanten, wahre Belohnung gegen Experten in 40 von 40.
* **Eigenschaften** (`tests/test_eigenschaften_rueckschluss.py`): Verschiebung und Skalierung der Belohnung ändern nichts, kein negativer Regret in der Stichprobe, der Mindestrand der LP-Lösung ist nicht kleiner als der der wahren Belohnung, ohne Rutschen ändert *N* nichts, die Reihenfolge der Paare ändert nichts, Regel E erklärt die Läufe in allen geprüften Fällen (bis auf numerische Toleranz), die Schranke |*R*| ≤ 1.
* **Randfälle** (`tests/test_edge_cases.py`: die Ecken von Kantenlänge, Regalanteil, Rutschen und Läufen mit mehreren Regeln und λ), **Verdikte** (`tests/test_verdicts.py`), **Zahlen der README** (`tests/test_claims.py`, die Reihen werden auf mehrere Prozesse verteilt), **Presets** (`tests/test_presets.py`).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an Minimum und Maximum, jede Regel und jedes λ, alle Belohnungen der Kartenauswahl, alle Minima und alle Maxima zugleich, die beiden Messreihen-Knöpfe), Layout und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `bewertung.py` | Rückgabe, Regret, Besuche (exakt aus Zustandsverteilungen) |
| `experte.py` | Value Iteration, Experte |
| `labyrinth.py` | Labyrinth, Übergangsmodell, Läufe |
| `lerner.py` | Tabelle, 1-NN, flacher Gini-Baum (hier nur die Tabelle genutzt) |
| `rsz_algorithm.py` | Theorem-3-Zeilen, *Q*\*, lineare Programme, Auswahlregeln, Bewertung |
| `rsz_constants.py` | Regler-Grenzen, Regeln, λ-Werte, feste Annahmen, Farben, Presets |
| `rsz_evaluation.py` | Analyse eines Labyrinths, Messreihen, feste Fälle, Verdikte |
| `rsz_layout.py` | Fester Kopf (Stylesheet) |
| `rsz_presets.py` | Permalink (Begrenzen), Presets, Zufalls-Seed-Button |
| `rsz_rng.py` | Zufallsquelle SplitMix64 |
| `rsz_visualization.py` | Plotly-Abbildungen (Belohnungskarte, Messreihe, Ausfälle) |
| `rsz_welt.py` | Labyrinth, Experte und Läufe zu einer Instanz |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt; `scipy` ist neu gegenüber den Stücken davor, für das lineare Programm) |
| `tests/` | Handrechnung, Orakel, Literatur, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Merkmale statt Tabellenbelohnung:** gehört zum nächsten Stück (Maximale Entropie).
* **Rückschluss aus verrauschtem Verhalten:** ein eigener Befund, würde das Stück verbreitern.
* **Aussagen aus Abschnitt 5 der Quelle** (Rückschluss aus Trajektorien): nicht gelesen.
* **Weitere Löser oder Regeln** (zum Beispiel eine Strafe auf die Glattheit der Belohnung): nicht untersucht.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 9597
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

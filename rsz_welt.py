"""Die Welt dieser Demo: ein Labyrinth mit seinem Experten und dessen Läufe (derselbe Zufallsstrom wie in den Stücken 1 bis 4 der Reihe)."""

from dataclasses import dataclass

import numpy as np

import bewertung as B
import rsz_constants as C
from experte import einhot, experten_politik
from labyrinth import Labyrinth, lauf, neues_labyrinth
from rsz_rng import SplitMix64


@dataclass(frozen=True)
class Instanz:
    """Welt mit ihrem Experten."""
    lab: Labyrinth
    T: int
    aktion: np.ndarray       # a*(s)
    experte: np.ndarray      # einhot-Politik des Experten


def baue_labyrinth(groesse: int, regal: int, seed: int, rutschen: int) -> Instanz:
    lab = neues_labyrinth(groesse, groesse, seed, regal / 100.0, rutschen / 100.0)
    aktion = experten_politik(lab)
    return Instanz(lab, B.horizont(groesse, groesse), aktion, einhot(aktion))


def experten_laeufe(inst: Instanz, seed: int, n: int) -> list:
    """`n` Läufe des Experten, je als Liste von Paaren (Zustand, Aktion); Zufalls-Seed = Seed + Versatz (derselbe Strom wie in den Stücken 1 bis 4).
    Die ersten k Läufe von n Läufen sind dieselben wie bei k Läufen."""
    rng = SplitMix64(seed + C.DEMO_SEED_VERSATZ)
    return [lauf(inst.lab, inst.experte, inst.T, rng) for _ in range(n)]


def paare_aus(laeufe: list) -> list:
    return [paar for l in laeufe for paar in l]

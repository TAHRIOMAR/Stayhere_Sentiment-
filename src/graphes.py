"""Style commun des graphiques du projet (matplotlib).

Couleurs :
- chaque résidence garde toujours la même couleur, dans l'ordre de config.RESIDENCES
  (palette catégorielle à ordre fixe, validée pour le daltonisme) ;
- la polarité (satisfait / mitigé / insatisfait, positif / négatif) utilise une
  paire divergente bleu <-> rouge avec un gris neutre au milieu.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402

FIGURES = config.RACINE / "rapport" / "figures"
TABLES = config.RACINE / "rapport" / "tables"

# Palette catégorielle (ordre fixe, jamais recyclé au-delà de 8)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

# Polarité (paire divergente + neutre)
POSITIF = "#2a78d6"
NEUTRE = "#b9b7ae"
NEGATIF = "#e34948"
COULEURS_CATEGORIES = {"satisfait": POSITIF, "mitigé": NEUTRE, "insatisfait": NEGATIF}
COULEURS_SENTIMENT = {"positif": POSITIF, "neutre": NEUTRE, "négatif": NEGATIF}

# Encre et habillage
SURFACE = "#fcfcfb"
ENCRE = "#0b0b0b"
ENCRE_2 = "#52514e"
DISCRET = "#898781"
GRILLE = "#e1e0d9"
AXE = "#c3c2b7"


def rang_residence(nom: str) -> int:
    """Rang d'une résidence dans config.RESIDENCES (clé de tri des affichages)."""
    noms = [r["residence"] for r in config.RESIDENCES]
    return noms.index(nom) if nom in noms else len(noms)


def _fiche(nom: str) -> dict:
    return next((r for r in config.RESIDENCES if r["residence"] == nom), {})


def nom_court(nom: str) -> str:
    """Libellé court d'une résidence (clé « court » de config.py, sinon le premier mot)."""
    return _fiche(nom).get("court", nom.split(" ")[0])


def cle_residence(nom: str) -> str:
    """Identifiant unique pour les noms de fichiers (slug Booking de la résidence)."""
    return _fiche(nom).get("slug", nom.lower().replace(" ", "-"))


def villes() -> list[str]:
    """Villes dans l'ordre de première apparition dans config.RESIDENCES."""
    return list(dict.fromkeys(r["ville"] for r in config.RESIDENCES))


def rang_ville(ville: str) -> int:
    v = villes()
    return v.index(ville) if ville in v else len(v)


def couleur_ville(ville: str) -> str:
    """Couleur fixe d'une ville (palette catégorielle à ordre fixe)."""
    rang = rang_ville(ville)
    return SERIES[rang] if rang < len(SERIES) else DISCRET


def ville_de(nom: str) -> str:
    return _fiche(nom).get("ville", "")


def couleur_residence(nom: str) -> str:
    """Une résidence prend la couleur de sa ville : avec 9 résidences, une couleur par
    résidence dépasserait ce que l'œil distingue (et la palette de 8 couleurs)."""
    return couleur_ville(ville_de(nom))


def appliquer_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "figure.dpi": 110, "savefig.dpi": 150,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": ENCRE, "axes.labelcolor": ENCRE_2,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 20, "axes.edgecolor": AXE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": DISCRET, "ytick.color": DISCRET,
        "xtick.labelcolor": ENCRE_2, "ytick.labelcolor": ENCRE_2,
        "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def sous_titre(ax, texte: str) -> None:
    """Ligne explicative grise sous le titre du graphique."""
    ax.text(0, 1.01, texte, transform=ax.transAxes, fontsize=9, color=ENCRE_2,
            va="bottom", ha="left")


def enregistrer(fig, nom: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    chemin = FIGURES / f"{nom}.png"
    fig.savefig(chemin, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure → {chemin.relative_to(config.RACINE)}")
    return chemin


def enregistrer_table(df, nom: str) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    chemin = TABLES / f"{nom}.csv"
    df.to_csv(chemin, encoding="utf-8-sig")
    return chemin

"""Phase 4 — Classification des avis par sentiment (modèle multilingue).

Chaque avis avec texte (titre + « a aimé » + « n'a pas aimé ») est classé
positif / neutre / négatif par un modèle XLM-RoBERTa multilingue
(cardiffnlp/twitter-xlm-roberta-base-sentiment : fr, en, ar, es, it, de, pt…),
avec un score de sentiment = P(positif) − P(négatif), entre −1 et +1.

Le sentiment du texte est ensuite confronté à la note Booking : les avis où
les deux divergent (note haute mais texte négatif, ou l'inverse) sont exportés
pour relecture — ce sont souvent des irritants que la note seule masque.

Entrée  : data/processed/avis_propres.csv
Sorties : data/processed/avis_sentiment.csv, rapport/figures/07-08*.png,
          rapport/tables/avis_a_examiner.csv

    python src/04_sentiment.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import graphes as g
from modele_sentiment import MODELE, classer

ORDRE_SENTIMENT = ["positif", "neutre", "négatif"]
ORDRE_CATEGORIES = ["satisfait", "mitigé", "insatisfait"]


def concordance(ligne: pd.Series) -> str:
    if pd.isna(ligne["sentiment"]):
        return "sans texte"
    attendu = {"satisfait": "positif", "mitigé": "neutre", "insatisfait": "négatif"}
    if attendu.get(ligne["categorie_note"]) == ligne["sentiment"]:
        return "cohérent"
    if ligne["categorie_note"] == "satisfait" and ligne["sentiment"] == "négatif":
        return "note haute, texte négatif"
    if ligne["categorie_note"] == "insatisfait" and ligne["sentiment"] == "positif":
        return "note basse, texte positif"
    return "écart modéré"


# ---------------------------------------------------------------- graphiques

def fig_sentiment_residences(df: pd.DataFrame) -> None:
    t = df[df["a_du_texte"]]
    parts = pd.crosstab(t["residence"], t["sentiment"], normalize="index") * 100
    parts = parts.loc[sorted(parts.index, key=g.rang_residence)]
    parts.loc["Ensemble"] = t["sentiment"].value_counts(normalize=True) * 100
    parts = parts.reindex(columns=ORDRE_SENTIMENT, fill_value=0).iloc[::-1]
    effectifs = t["residence"].value_counts()
    effectifs["Ensemble"] = len(t)

    fig, ax = plt.subplots(figsize=(9, 0.8 * len(parts) + 1.6))
    gauche = np.zeros(len(parts))
    for s in ORDRE_SENTIMENT:
        v = parts[s].values
        ax.barh(parts.index, v, left=gauche, height=0.55, color=g.COULEURS_SENTIMENT[s],
                edgecolor=g.SURFACE, linewidth=2, label=s.capitalize())
        for i, (val, l) in enumerate(zip(v, gauche)):
            if val >= 7:
                ax.text(l + val / 2, i, f"{val:.0f} %", ha="center", va="center", fontsize=9,
                        color="white" if s != "neutre" else g.ENCRE)
        gauche += v
    ax.set_yticks(range(len(parts)), [f"{r}\n({effectifs[r]} avis)" for r in parts.index])
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f} %")
    ax.grid(axis="y", visible=False)
    ax.set_title("Sentiment exprimé dans le texte des avis")
    g.sous_titre(ax, "Avis avec texte uniquement ; classification par modèle multilingue XLM-RoBERTa")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    g.enregistrer(fig, "07_sentiment_par_residence")


def fig_note_vs_sentiment(df: pd.DataFrame) -> None:
    t = df[df["a_du_texte"]]
    tab = pd.crosstab(t["categorie_note"], t["sentiment"]).reindex(
        index=ORDRE_CATEGORIES, columns=ORDRE_SENTIMENT, fill_value=0)
    parts = tab.div(tab.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cmap = matplotlib_rampe()
    ax.imshow(parts.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(parts.shape[0]):
        for j in range(parts.shape[1]):
            v = parts.values[i, j]
            ax.text(j, i, f"{v:.0f} %\n({tab.values[i, j]})", ha="center", va="center",
                    fontsize=10, color="white" if v > 55 else g.ENCRE)
    ax.set_xticks(range(3), [s.capitalize() for s in ORDRE_SENTIMENT])
    ax.set_yticks(range(3), [f"{c.capitalize()}\n({tab.sum(axis=1)[c]} avis)" for c in ORDRE_CATEGORIES])
    ax.set_xlabel("Sentiment du texte (modèle)")
    ax.set_ylabel("Catégorie selon la note Booking")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("La note et le texte racontent-ils la même chose ?")
    g.sous_titre(ax, "Part de chaque sentiment par catégorie de note (ligne = 100 %)")
    g.enregistrer(fig, "08_note_vs_sentiment")


def matplotlib_rampe():
    from matplotlib.colors import LinearSegmentedColormap
    # Rampe séquentielle bleue (une seule teinte, clair -> foncé)
    return LinearSegmentedColormap.from_list(
        "bleu", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95"])


def main() -> None:
    g.appliquer_style()
    df = pd.read_csv(config.DATA_PROCESSED / "avis_propres.csv")
    textes = df.loc[df["a_du_texte"], "texte_complet"].fillna("").tolist()
    print(f"Classification de {len(textes)} avis avec texte (modèle {MODELE})…")

    scores = classer(textes)
    scores.index = df.index[df["a_du_texte"]]
    df = df.join(scores)
    df["concordance_note_texte"] = df.apply(concordance, axis=1)

    sortie = config.DATA_PROCESSED / "avis_sentiment.csv"
    df.to_csv(sortie, index=False, encoding="utf-8-sig")
    print(f"→ {sortie}\n")

    t = df[df["a_du_texte"]]
    agregats = dict(
        avis_texte=("sentiment", "size"),
        pct_positif=("sentiment", lambda s: 100 * (s == "positif").mean()),
        pct_neutre=("sentiment", lambda s: 100 * (s == "neutre").mean()),
        pct_negatif=("sentiment", lambda s: 100 * (s == "négatif").mean()),
        score_moyen=("score_sentiment", "mean"),
    )
    synthese = t.groupby("residence").agg(**agregats).round(2)
    synthese = synthese.loc[sorted(synthese.index, key=g.rang_residence)]
    g.enregistrer_table(synthese, "sentiment_par_residence")
    print("Sentiment par résidence :\n", synthese.to_string(), "\n")
    villes = t.groupby("ville").agg(**agregats).round(2)
    villes = villes.loc[sorted(villes.index, key=g.rang_ville)]
    g.enregistrer_table(villes, "sentiment_par_ville")
    print("Sentiment par ville :\n", villes.to_string(), "\n")

    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(t["note"], t["score_sentiment"])
        print(f"Corrélation note / score de sentiment (Spearman) : ρ = {rho:.2f} (p = {p:.1e})")
    except ImportError:
        pass
    print("Concordance note / texte :\n",
          t["concordance_note_texte"].value_counts().to_string(), "\n")

    a_examiner = t[t["concordance_note_texte"].isin(
        ["note haute, texte négatif", "note basse, texte positif"])]
    colonnes = ["id_avis", "residence", "date_avis", "note", "sentiment", "score_sentiment",
                "concordance_note_texte", "langue", "positif", "negatif"]
    a_examiner[colonnes].sort_values("score_sentiment").to_csv(
        g.TABLES / "avis_a_examiner.csv", index=False, encoding="utf-8-sig")
    print(f"{len(a_examiner)} avis discordants → rapport/tables/avis_a_examiner.csv")

    fig_sentiment_residences(df)
    fig_note_vs_sentiment(df)


if __name__ == "__main__":
    main()

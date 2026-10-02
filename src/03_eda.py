"""Phase 3 — Analyse exploratoire : niveau de satisfaction par ville, résidence et profil.

Répond aux questions business 1 et 2 :
  1. Quel est le niveau de satisfaction global, et comment évolue-t-il ?
  2. Quelles différences entre villes, entre résidences, et selon le profil du client ?

Les graphiques de tendance et de profils sont au niveau ville (une couleur par ville) ;
le détail par résidence est donné par le classement avec intervalles de confiance et
par la répartition satisfaits / mitigés / insatisfaits.

Entrée  : data/processed/avis_propres.csv
Sorties : rapport/figures/0*.png, rapport/tables/*.csv + synthèse dans la console

    python src/03_eda.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import graphes as g

ORDRE_CATEGORIES = ["satisfait", "mitigé", "insatisfait"]
MIN_AVIS = 10       # effectif minimal pour afficher une moyenne par groupe
MIN_AVIS_MOIS = 15  # effectif minimal pour afficher une moyenne mensuelle
MOIS_FR = ["janv.", "févr.", "mars", "avr.", "mai", "juin",
           "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def charger() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_PROCESSED / "avis_propres.csv", parse_dates=["date_avis"])
    return df[df["categorie_note"] != "inconnue"]


def indicateurs(x: pd.DataFrame) -> pd.Series:
    parts = x["categorie_note"].value_counts(normalize=True)
    sat, insat = parts.get("satisfait", 0), parts.get("insatisfait", 0)
    # Intervalle de confiance à 95 % de la note moyenne (approximation normale)
    marge = 1.96 * x["note"].std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return pd.Series({
        "ville": x["ville"].iloc[0] if x["ville"].nunique() == 1 else "Toutes",
        "avis": len(x),
        "note_moyenne": x["note"].mean(),
        "ic95_bas": x["note"].mean() - marge,
        "ic95_haut": x["note"].mean() + marge,
        "note_mediane": x["note"].median(),
        "pct_satisfaits": 100 * sat,
        "pct_mitiges": 100 * parts.get("mitigé", 0),
        "pct_insatisfaits": 100 * insat,
        "indice_net": 100 * (sat - insat),
        "pct_avec_texte": 100 * x["a_du_texte"].mean(),
        "pct_reponse_etablissement": 100 * x["reponse_etablissement"].mean(),
    })


def kpis(df: pd.DataFrame, par: str) -> pd.DataFrame:
    """Indicateurs par résidence ou par ville, + ensemble."""
    cle = g.rang_residence if par == "residence" else g.rang_ville
    lignes = [indicateurs(x).rename(nom) for nom, x in df.groupby(par)]
    lignes = sorted(lignes, key=lambda s: cle(s.name)) + [indicateurs(df).rename("Ensemble")]
    return pd.DataFrame(lignes).infer_objects().round(2)


def tester(groupes: dict[str, np.ndarray]) -> tuple[str, float] | None:
    try:
        from scipy import stats
    except ImportError:
        return None
    valeurs = [v for v in groupes.values() if len(v) > 1]
    if len(valeurs) < 2:
        return None
    if len(valeurs) == 2:
        return "Mann-Whitney", stats.mannwhitneyu(*valeurs).pvalue
    return "Kruskal-Wallis", stats.kruskal(*valeurs).pvalue


def tests_ecarts(df: pd.DataFrame) -> pd.DataFrame:
    """Écarts de note significatifs ? Entre villes, entre toutes les résidences, et entre
    résidences d'une même ville."""
    lignes = []
    cas = [("Entre villes", {v: x["note"].values for v, x in df.groupby("ville")}),
           ("Entre toutes les résidences",
            {r: x["note"].values for r, x in df.groupby("residence")})]
    for ville, x in df.groupby("ville"):
        if x["residence"].nunique() > 1:
            cas.append((f"Entre résidences de {ville}",
                        {r: y["note"].values for r, y in x.groupby("residence")}))
    for libelle, groupes in cas:
        res = tester(groupes)
        if res:
            lignes.append({"comparaison": libelle, "test": res[0], "p_valeur": res[1],
                           "significatif_5pct": res[1] < 0.05})
    return pd.DataFrame(lignes).set_index("comparaison")


# ---------------------------------------------------------------- graphiques

def fig_repartition(df: pd.DataFrame) -> None:
    """Satisfaits / mitigés / insatisfaits : total de chaque ville puis ses résidences."""
    lignes, libelles, gras = [], [], []
    for ville in sorted(df["ville"].unique(), key=g.rang_ville):
        dv = df[df["ville"] == ville]
        lignes.append(dv["categorie_note"].value_counts(normalize=True) * 100)
        libelles.append(f"{ville.upper()} — total ({len(dv)} avis)")
        gras.append(True)
        for res in sorted(dv["residence"].unique(), key=g.rang_residence):
            dr = dv[dv["residence"] == res]
            lignes.append(dr["categorie_note"].value_counts(normalize=True) * 100)
            libelles.append(f"{g.nom_court(res)} ({len(dr)} avis)")
            gras.append(False)
    lignes.append(df["categorie_note"].value_counts(normalize=True) * 100)
    libelles.append(f"ENSEMBLE ({len(df)} avis)")
    gras.append(True)
    parts = pd.DataFrame(lignes).reindex(columns=ORDRE_CATEGORIES, fill_value=0).fillna(0)
    parts.index = libelles
    parts, gras = parts.iloc[::-1], gras[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(parts) + 1.6))
    gauche = np.zeros(len(parts))
    for cat in ORDRE_CATEGORIES:
        valeurs = parts[cat].values
        ax.barh(range(len(parts)), valeurs, left=gauche, height=0.62,
                color=g.COULEURS_CATEGORIES[cat], edgecolor=g.SURFACE, linewidth=2,
                label=cat.capitalize())
        for i, (v, l) in enumerate(zip(valeurs, gauche)):
            if v >= 7:  # étiquette seulement si elle tient dans le segment
                ax.text(l + v / 2, i, f"{v:.0f} %", ha="center", va="center", fontsize=8.5,
                        color="white" if cat != "mitigé" else g.ENCRE)
        gauche += valeurs
    ax.set_yticks(range(len(parts)), parts.index)
    for etiquette, est_gras in zip(ax.get_yticklabels(), gras):
        if est_gras:
            etiquette.set_fontweight("bold")
            etiquette.set_color(g.ENCRE)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f} %")
    ax.grid(axis="y", visible=False)
    ax.set_title("Répartition des clients selon leur note, par ville et par résidence")
    g.sous_titre(ax, "Satisfait : note ≥ 8   ·   Mitigé : 6 à 7,9   ·   Insatisfait : < 6")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.06))
    g.enregistrer(fig, "01_repartition_satisfaction")


def fig_classement(table: pd.DataFrame, moyenne: float) -> None:
    """Note moyenne de chaque résidence avec son intervalle de confiance à 95 %."""
    t = table.drop(index="Ensemble").sort_values("note_moyenne")
    fig, ax = plt.subplots(figsize=(9.5, 0.48 * len(t) + 1.9))
    y = np.arange(len(t))
    for i, (res, row) in enumerate(t.iterrows()):
        c = g.couleur_ville(row["ville"])
        ax.plot([row["ic95_bas"], row["ic95_haut"]], [i, i], color=c, linewidth=2.5,
                alpha=0.35, solid_capstyle="round")
        ax.scatter(row["note_moyenne"], i, s=70, color=c, edgecolor=g.SURFACE, linewidth=2,
                   zorder=3)
        ax.text(row["ic95_haut"] + 0.04, i, f"{row['note_moyenne']:.2f}".replace(".", ","),
                va="center", fontsize=9, color=g.ENCRE_2)
    ax.axvline(moyenne, color=g.AXE, linewidth=1)
    ax.set_yticks(y, [f"{g.nom_court(r)}  ({int(t.loc[r, 'avis'])})" for r in t.index])
    ax.set_xlabel("Note moyenne (sur 10) et intervalle de confiance à 95 %")
    ax.grid(axis="y", visible=False)
    for ville in sorted(t["ville"].unique(), key=g.rang_ville):
        ax.scatter([], [], s=70, color=g.couleur_ville(ville), label=ville)
    ax.legend(ncol=len(t["ville"].unique()), loc="upper center",
              bbox_to_anchor=(0.5, -0.1 - 0.3 / len(t)))
    ax.set_title("Classement des résidences")
    g.sous_titre(ax, "Entre parenthèses : nombre d'avis ; trait vertical = moyenne générale ; "
                     "deux résidences dont les barres se chevauchent ne diffèrent pas nettement")
    g.enregistrer(fig, "01b_classement_residences")


def fig_distribution_notes(df: pd.DataFrame) -> None:
    liste = sorted(df["ville"].unique(), key=g.rang_ville)
    notes = np.arange(1, 11)
    fig, axes = plt.subplots(1, len(liste), figsize=(4.4 * len(liste), 3.8),
                             sharey=True, squeeze=False)
    for ax, ville in zip(axes[0], liste):
        x = df[df["ville"] == ville]
        parts = (x["note"].round().value_counts(normalize=True) * 100).reindex(notes, fill_value=0)
        ax.bar(notes, parts.values, width=0.7, color=g.couleur_ville(ville))
        ax.axvline(x["note"].mean(), color=g.ENCRE_2, linewidth=1)
        ax.text(x["note"].mean() - 0.15, parts.max() * 0.95,
                f"moyenne {x['note'].mean():.2f}".replace(".", ","),
                ha="right", fontsize=9, color=g.ENCRE_2)
        ax.set_xticks(notes)
        ax.set_title(f"{ville} ({len(x)} avis)", fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f} %")
    axes[0][0].set_ylabel("Part des avis")
    fig.suptitle("Distribution des notes Booking (sur 10) par ville", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    g.enregistrer(fig, "02_distribution_notes")


def fig_evolution(df: pd.DataFrame) -> pd.DataFrame:
    mensuel = df.groupby(["mois", "ville"])["note"].agg(["mean", "count"]).reset_index()
    mois = sorted(df["mois"].unique())
    liste = sorted(df["ville"].unique(), key=g.rang_ville)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    largeur = 0.8 / len(liste)
    for i, ville in enumerate(liste):
        x = mensuel[mensuel["ville"] == ville].set_index("mois").reindex(mois)
        pos = np.arange(len(mois))
        c = g.couleur_ville(ville)
        # Moyenne masquée si le mois compte trop peu d'avis (non fiable)
        moyenne = x["mean"].where(x["count"] >= MIN_AVIS_MOIS)
        if moyenne.notna().sum() < 3:
            # Trop peu de mois exploitables (ex. Agadir) : voir le tableau trimestriel
            ax2.bar(pos + (i - (len(liste) - 1) / 2) * largeur, x["count"].fillna(0),
                    width=largeur, color=c, edgecolor=g.SURFACE, linewidth=1,
                    label=f"{ville} (volume trop faible pour une moyenne mensuelle)")
            continue
        ax1.plot(pos, moyenne, marker="o", color=c, label=ville)
        dernier = moyenne.last_valid_index()
        if dernier is not None:
            ax1.annotate(f"{moyenne[dernier]:.1f}".replace(".", ","),
                         (mois.index(dernier), moyenne[dernier]), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=9, color=g.ENCRE_2)
        ax2.bar(pos + (i - (len(liste) - 1) / 2) * largeur, x["count"].fillna(0),
                width=largeur, color=c, edgecolor=g.SURFACE, linewidth=1)
    ax1.axhline(8, color=g.AXE, linewidth=1)
    ax1.set_ylabel("Note moyenne")
    ax1.set_title("Évolution mensuelle de la satisfaction par ville")
    g.sous_titre(ax1, f"Note moyenne par mois de dépôt de l'avis ; trait gris = seuil « satisfait » "
                      f"(8) ; point masqué si le mois compte moins de {MIN_AVIS_MOIS} avis")
    ax1.legend(loc="lower left", ncol=len(liste))
    ax2.set_ylabel("Nombre d'avis")
    ax2.grid(axis="x", visible=False)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="upper right", fontsize=8)
    etiquettes = [f"{MOIS_FR[int(m[5:]) - 1]} {m[2:4]}" for m in mois]
    ax2.set_xticks(range(len(mois)), etiquettes)
    fig.tight_layout()
    g.enregistrer(fig, "03_evolution_mensuelle")

    trimestre = df.assign(trimestre=df["date_avis"].dt.to_period("Q").astype(str))
    par_ville = trimestre.pivot_table(index="trimestre", columns="ville", values="note",
                                      aggfunc=["mean", "count"]).round(2)
    par_residence = trimestre.pivot_table(index="trimestre", columns="residence", values="note",
                                          aggfunc=["mean", "count"]).round(2)
    g.enregistrer_table(par_residence, "evolution_trimestrielle_residences")
    return par_ville


def fig_moyenne_par_groupe(df: pd.DataFrame, colonne: str, titre: str, nom: str,
                           max_groupes: int = 10) -> pd.DataFrame:
    """Dot plot : note moyenne par groupe (ensemble + chaque ville)."""
    ensemble = df.groupby(colonne)["note"].agg(["mean", "count"])
    ensemble = ensemble[ensemble["count"] >= MIN_AVIS].sort_values("count", ascending=False)
    ensemble = ensemble.head(max_groupes).sort_values("mean")
    groupes = list(ensemble.index)
    liste = sorted(df["ville"].unique(), key=g.rang_ville)

    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(groupes) + 1.8))
    y = np.arange(len(groupes))
    nb_series = pd.Series(0, index=groupes)
    for ville in liste:
        x = df[df["ville"] == ville].groupby(colonne)["note"].agg(["mean", "count"])
        x = x.reindex(groupes)
        x.loc[x["count"] < 5, "mean"] = np.nan  # trop peu d'avis pour une moyenne fiable
        nb_series += x["mean"].notna().astype(int)
        ax.scatter(x["mean"], y, s=55, color=g.couleur_ville(ville), label=ville,
                   edgecolor=g.SURFACE, linewidth=2, zorder=3)
    # Le losange « Ensemble » n'a de sens que si plusieurs villes contribuent
    # (sinon il masquerait le point de l'unique ville concernée).
    moyenne_ensemble = ensemble["mean"].where(nb_series.reindex(ensemble.index) > 1)
    ax.scatter(moyenne_ensemble, y, s=80, marker="D", color=g.ENCRE_2,
               label="Ensemble", zorder=4, edgecolor=g.SURFACE, linewidth=2)
    ax.set_yticks(y, [f"{grp}  ({int(ensemble.loc[grp, 'count'])})" for grp in groupes])
    ax.axvline(df["note"].mean(), color=g.AXE, linewidth=1)
    ax.set_xlim(min(6, np.nanmin(ensemble["mean"]) - 0.3), 10)
    ax.set_xlabel("Note moyenne (sur 10)")
    ax.grid(axis="y", visible=False)
    ax.set_title(titre)
    g.sous_titre(ax, f"Entre parenthèses : nombre d'avis ; groupes d'au moins {MIN_AVIS} avis ; "
                     "point de ville masqué sous 5 avis ; trait vertical = moyenne générale")
    ax.legend(ncol=len(liste) + 1, loc="upper center",
              bbox_to_anchor=(0.5, -0.1 - 0.4 / len(groupes)))
    g.enregistrer(fig, nom)
    return ensemble.round(2)


def main() -> None:
    g.appliquer_style()
    df = charger()
    print(f"=== Analyse exploratoire — {len(df)} avis, {df['residence'].nunique()} résidences, "
          f"{df['ville'].nunique()} villes, "
          f"{df['date_avis'].min():%d/%m/%Y} → {df['date_avis'].max():%d/%m/%Y} ===\n")

    par_residence = kpis(df, "residence")
    par_ville = kpis(df, "ville")
    g.enregistrer_table(par_residence, "kpi_satisfaction")
    g.enregistrer_table(par_ville, "kpi_villes")
    colonnes = ["avis", "note_moyenne", "pct_satisfaits", "pct_insatisfaits",
                "pct_reponse_etablissement"]
    print("Q1/Q2. Par ville :\n", par_ville[colonnes].to_string(), "\n")
    print("Q2. Par résidence :\n",
          par_residence[["ville"] + colonnes + ["ic95_bas", "ic95_haut"]].to_string(), "\n")

    tests = tests_ecarts(df)
    g.enregistrer_table(tests, "tests_ecarts")
    print("Tests statistiques (écarts de note) :\n", tests.round(4).to_string(), "\n")

    fig_repartition(df)
    fig_classement(par_residence, df["note"].mean())
    fig_distribution_notes(df)
    trimestriel = fig_evolution(df)
    g.enregistrer_table(trimestriel, "evolution_trimestrielle")
    print("Q1. Évolution trimestrielle par ville (moyenne et nombre d'avis) :\n",
          trimestriel.to_string(), "\n")

    profils = {
        "type_voyageur": ("Satisfaction selon le type de voyageur", "04_note_type_voyageur"),
        "pays": ("Satisfaction selon le pays du client (10 pays les plus représentés)", "05_note_pays"),
        "chambre": ("Satisfaction selon le type de logement", "06_note_chambre"),
    }
    for colonne, (titre, nom) in profils.items():
        res = fig_moyenne_par_groupe(df, colonne, titre, nom)
        g.enregistrer_table(res, f"note_par_{colonne}")
        print(f"Q2. Note moyenne par {colonne} :\n", res.to_string(), "\n")

    duree = df.assign(sejour=pd.cut(df["nuits"], [0, 1, 3, 7, 100],
                                    labels=["1 nuit", "2-3 nuits", "4-7 nuits", "8 nuits et +"]))
    duree = duree.groupby("sejour", observed=True)["note"].agg(["mean", "count"]).round(2)
    g.enregistrer_table(duree, "note_par_duree_sejour")
    print("Q2. Note moyenne par durée de séjour :\n", duree.to_string())


if __name__ == "__main__":
    main()

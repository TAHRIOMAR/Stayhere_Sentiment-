"""Phase 7 — Export Power BI : tables d'un modèle en étoile, prêtes à importer.

Tables produites (data/powerbi/) :
  - fait_avis.csv       : un avis par ligne (note, sentiment, profil voyageur, textes)
  - fait_aspects.csv    : un couple (avis, thème cité) par ligne, avec sa polarité
  - fait_verbatims.csv  : exemples de propositions négatives par thème et résidence
  - dim_residence.csv   : résidences et villes (avec colonnes d'ordre de tri)
  - dim_theme.csv       : thèmes (avec impact et priorité calculés sur tout le réseau)
  - dim_date.csv        : calendrier continu couvrant toutes les dates d'avis

Relations à créer dans Power BI (toutes plusieurs-à-un, filtrage simple) :
  fait_avis[id_residence]      → dim_residence[id_residence]
  fait_avis[date_avis]         → dim_date[date]
  fait_aspects[id_avis]        → fait_avis[id_avis]
  fait_aspects[theme]          → dim_theme[theme]
  fait_verbatims[id_residence] → dim_residence[id_residence]
  fait_verbatims[theme]        → dim_theme[theme]

Format des CSV : séparateur « ; », décimale « , », UTF-8 avec BOM, dates AAAA-MM-JJ,
booléens 0/1 (additionnables en DAX). C'est le format attendu par Power BI Desktop
réglé en français : l'import ne demande aucun paramètre régional. Les retours à la
ligne des textes d'avis sont remplacés par des espaces (une ligne CSV = un avis).

Entrées : data/processed/avis_sentiment.csv, data/processed/aspects_par_avis.csv,
          rapport/tables/themes_synthese.csv, rapport/tables/verbatims_irritants.csv

    python src/07_export_powerbi.py
"""
from __future__ import annotations

import pandas as pd

import config
import graphes as g

SORTIE = config.RACINE / "data" / "powerbi"
SEPARATEUR = ";"
DECIMALE = ","

MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin",
        "juil.", "août", "sept.", "oct.", "nov.", "déc."]
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
POLARITES = {1: "force", -1: "irritant", 0: "mixte"}


def ecrire(df: pd.DataFrame, nom: str) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    chemin = SORTIE / f"{nom}.csv"
    df.to_csv(chemin, sep=SEPARATEUR, decimal=DECIMALE, index=False, encoding="utf-8-sig")
    print(f"  {nom:<15} {len(df):>6} lignes → {chemin.relative_to(config.RACINE)}")


def aplatir(textes: pd.Series) -> pd.Series:
    """Remplace retours à la ligne et tabulations par des espaces."""
    return textes.str.replace(r"\s*[\r\n\t]+\s*", " ", regex=True)


def dim_residence(avis: pd.DataFrame) -> pd.DataFrame:
    residences = sorted(avis["residence"].unique(), key=g.rang_residence)
    return pd.DataFrame({
        "id_residence": [g.cle_residence(r) for r in residences],
        "residence": residences,
        "residence_court": [g.nom_court(r) for r in residences],
        "ville": [g.ville_de(r) for r in residences],
        "ordre_residence": [g.rang_residence(r) + 1 for r in residences],
        "ordre_ville": [g.rang_ville(g.ville_de(r)) + 1 for r in residences],
        "couleur_ville": [g.couleur_ville(g.ville_de(r)) for r in residences],
    })


def dim_date(dates: pd.Series) -> pd.DataFrame:
    """Calendrier continu, du 1er janvier de la première année au 31 décembre de la dernière."""
    jours = pd.date_range(f"{dates.min().year}-01-01", f"{dates.max().year}-12-31", freq="D")
    t = pd.DataFrame({"date": jours})
    t["annee"] = jours.year
    t["trimestre"] = "T" + jours.quarter.astype(str)
    t["annee_trimestre"] = jours.year.astype(str) + "-" + t["trimestre"]
    t["ordre_trimestre"] = jours.year * 10 + jours.quarter
    t["mois_num"] = jours.month
    t["mois"] = [MOIS[m - 1] for m in jours.month]
    t["annee_mois"] = t["mois"] + " " + jours.year.astype(str)
    t["ordre_mois"] = jours.year * 100 + jours.month
    t["jour_semaine"] = [JOURS[d] for d in jours.dayofweek]
    t["num_jour_semaine"] = jours.dayofweek + 1
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    return t


def fait_avis(avis: pd.DataFrame) -> pd.DataFrame:
    t = avis.copy()
    t["id_residence"] = t["residence"].map(g.cle_residence)
    for col in ("a_du_texte", "reponse_etablissement"):
        t[col] = t[col].astype(bool).astype(int)
    for col in ("titre", "positif", "negatif"):
        t[col] = aplatir(t[col])
    colonnes = ["id_avis", "id_residence", "date_avis", "date_arrivee", "nuits",
                "note", "categorie_note", "pays", "type_voyageur", "chambre",
                "langue_avis", "a_du_texte", "nb_mots", "reponse_etablissement",
                "sentiment", "confiance", "score_sentiment",
                "p_positif", "p_neutre", "p_negatif", "concordance_note_texte",
                "titre", "positif", "negatif"]
    return t[colonnes]


def fait_aspects(aspects: pd.DataFrame) -> pd.DataFrame:
    """Format long : un thème cité par ligne. « mixte » = cité en force et en irritant
    dans le même avis ; il compte des deux côtés, comme dans 05_aspects.py."""
    themes = [c for c in aspects.columns if c not in ("id_avis", "residence", "note")]
    t = (aspects.melt(id_vars="id_avis", value_vars=themes, var_name="theme", value_name="valeur")
         .dropna(subset=["valeur"]))
    t["valeur"] = t["valeur"].astype(int)
    t["polarite"] = t["valeur"].map(POLARITES)
    t["est_force"] = t["valeur"].isin([1, 0]).astype(int)
    t["est_irritant"] = t["valeur"].isin([-1, 0]).astype(int)
    return t.drop(columns="valeur").sort_values(["id_avis", "theme"])


def dim_theme(aspects: pd.DataFrame, synthese: pd.DataFrame) -> pd.DataFrame:
    themes = [c for c in aspects.columns if c not in ("id_avis", "residence", "note")]
    t = pd.DataFrame({"theme": themes, "ordre_theme": range(1, len(themes) + 1)})
    # Indicateurs calculés sur tout le réseau (ne réagissent pas aux filtres du rapport)
    return t.merge(synthese[["theme", "impact_note", "priorite"]], on="theme", how="left").rename(
        columns={"impact_note": "impact_note_reseau", "priorite": "priorite_reseau"})


def fait_verbatims(verbatims: pd.DataFrame) -> pd.DataFrame:
    t = verbatims.copy()
    t["id_residence"] = t["residence"].map(g.cle_residence)
    t["verbatim"] = aplatir(t["verbatim"])
    return t[["theme", "id_residence", "note", "date_avis", "langue", "verbatim"]]


def controler(tables: dict[str, pd.DataFrame]) -> None:
    """Vérifie l'intégrité des relations du modèle (une erreur ici casserait Power BI)."""
    avis, aspects = tables["fait_avis"], tables["fait_aspects"]
    erreurs = []
    if avis["id_avis"].duplicated().any():
        erreurs.append("id_avis en double dans fait_avis")
    for nom, table, col, ref, col_ref in [
            ("fait_avis", avis, "id_residence", "dim_residence", "id_residence"),
            ("fait_avis", avis, "date_avis", "dim_date", "date"),
            ("fait_aspects", aspects, "id_avis", "fait_avis", "id_avis"),
            ("fait_aspects", aspects, "theme", "dim_theme", "theme"),
            ("fait_verbatims", tables["fait_verbatims"], "id_residence",
             "dim_residence", "id_residence"),
            ("fait_verbatims", tables["fait_verbatims"], "theme", "dim_theme", "theme")]:
        orphelins = set(table[col].dropna()) - set(tables[ref][col_ref])
        if orphelins:
            erreurs.append(f"{nom}[{col}] : {len(orphelins)} valeur(s) absente(s) de "
                           f"{ref}[{col_ref}], ex. {sorted(orphelins)[:3]}")
    if erreurs:
        raise SystemExit("Export interrompu :\n  - " + "\n  - ".join(erreurs))
    print("  contrôle des relations : OK")


def main() -> None:
    avis = pd.read_csv(config.DATA_PROCESSED / "avis_sentiment.csv")
    aspects = pd.read_csv(config.DATA_PROCESSED / "aspects_par_avis.csv")
    synthese = pd.read_csv(g.TABLES / "themes_synthese.csv")
    verbatims = pd.read_csv(g.TABLES / "verbatims_irritants.csv")
    print(f"=== Export Power BI — {len(avis)} avis ===")

    tables = {
        "fait_avis": fait_avis(avis),
        "fait_aspects": fait_aspects(aspects),
        "fait_verbatims": fait_verbatims(verbatims),
        "dim_residence": dim_residence(avis),
        "dim_theme": dim_theme(aspects, synthese),
        "dim_date": dim_date(pd.to_datetime(avis["date_avis"])),
    }
    controler(tables)
    for nom, table in tables.items():
        ecrire(table, nom)


if __name__ == "__main__":
    main()
